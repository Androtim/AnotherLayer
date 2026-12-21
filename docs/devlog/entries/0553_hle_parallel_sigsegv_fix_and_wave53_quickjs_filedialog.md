# Entry 0553: Parallel `al-hle` Test Race Fix & Wave 53 (QuickJS-NG, ImGuiFileDialog DX11/DX12, libexpat, llhttp, dr_libs + `_rmdir`, `_beginthread`)

Date: 2026-12-21
Branch: `entry553-hle-parallel-test-sigsegv-fix-and-wave53-quickjs-imgui-filedialog` (base `7e92f17`)

## Summary

Entry #553 eliminated the parallel `al-hle` unit-test race reported by contributor `@Duty188` on PR #92 (fixing the clipboard raw-pointer use-after-free hazard and unifying 15 `win64_os_ext` test modules under `GLOBAL_OS_EXT_TEST_LOCK`), verified 10/10 consecutive parallel `cargo test -p al-hle --lib` runs with zero failures and zero SIGSEGVs, built and ran five established permissive C/C++ Win64 suites for Wave 53 under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), added two missing UCRT exports (`_rmdir` and `_beginthread`), visually inspected captured GUI PNGs via `read_file`, and re-verified all 10 standard desktop and audio regressions.

## Priority 1: Parallel `al-hle` Test Race Root Cause & Fix

### Root Cause
- Auditing `crates/al-hle/src/win64_os_ext/` revealed multiple unit tests mutating the global `default_os_ext()` singleton without holding the canonical `crate::win64_os_ext::lock_global_os_ext_for_test()` (`GLOBAL_OS_EXT_TEST_LOCK`):
  - `engine_ui_sys.rs::entry315_client_to_screen_cursor_clip_focus_clipboard_and_wgl_forwarding` held only a private `entry315_ui_test_lock()` mutex while calling `attach_windows`, `attach_recorder`, `reset_clipboard_for_test()`, and dereferencing the raw pointer returned by `godot_batch3.get_clipboard_data(1)` outside any lock.
  - Because `godot_batch3.rs` stores clipboard payloads as `Pin<Box<[u8]>>` entries inside `Mutex<ClipboardState>` and drops them on `reset_clipboard_for_test()` / `empty_clipboard()` / `set_clipboard_data()`, running `entry315_client_to_screen...` concurrently with `comctl_comdlg_imm_ext.rs::user32_clipboard_synthesis_formats_sequence_and_listeners` freed buffers underneath raw pointers.
  - Reproducing that pair directly with `--test-threads=2` failed **198/200 runs** before the fix.
  - Fourteen additional `win64_os_ext` test modules also used private `ABI_TEST_LOCK` / `TEST_LOCK` mutexes or no lock (`cli_batch24_ext.rs::entry507_is_window_enabled_respects_disabled_set`) while mutating `default_os_ext()` or invoking global Win64 ABI exports.

### Fix
- Acquired `crate::win64_os_ext::lock_global_os_ext_for_test()` FIRST (before any module-local lock to prevent lock-order inversion) across all affected test functions and scoped guards in:
  - `crates/al-hle/src/win64_os_ext/engine_ui_sys.rs` (fixed both `entry315_...` and lock order in `monitor_info_enum_dpi_dwm_and_user32_window_helpers`)
  - `crates/al-hle/src/win64_os_ext/cli_batch24_ext.rs`
  - `crates/al-hle/src/win64_os_ext/godot_batch3.rs`
  - `crates/al-hle/src/win64_os_ext/godot_user32_batch6.rs`
  - `crates/al-hle/src/win64_os_ext/godot_user32_final_a_m.rs`
  - `crates/al-hle/src/win64_os_ext/godot_user32_final_n_z.rs`
  - `crates/al-hle/src/win64_os_ext/alacritty_ext.rs`
  - `crates/al-hle/src/win64_os_ext/secur32_ext.rs` (also removed the redundant outer lock before `ScopedDefaultSecur32Guard::acquire()` to avoid recursive deadlock)
  - `crates/al-hle/src/win64_os_ext/userenv_net_ext.rs`
  - `crates/al-hle/src/win64_os_ext/wintrust_ext.rs`
  - `crates/al-hle/src/win64_os_ext/xinput_ext.rs`
  - `crates/al-hle/src/win64_os_ext/kernel32_rsrc.rs`
  - `crates/al-hle/src/win64_os_ext/version_rsrc.rs`
  - `crates/al-hle/src/win64_os_ext/wininet_ext.rs`
  - `crates/al-hle/src/win64_os_ext/ucrt_cli_ext.rs`
- Note: With baseline `7e92f17` in this WSL environment, 20/20 default-thread runs and 10/10 `--test-threads=8` runs of the full binary happened not to hit `SIGSEGV`, while the targeted pair race failed 198/200 times (`rc=101`) prior to the fix and passed **200/200** after the fix.

### Verification
- Targeted race pair (`entry315_client_to_screen` vs `user32_clipboard_synthesis`, `--test-threads=2`): **198/200 FAIL -> 200/200 PASS**.
- Full parallel `cargo test -p al-hle --lib` (default threads): **10/10 consecutive PASS** (`1025 passed; 0 failed; 1 ignored`, `11.03-11.36s` each, `fail=0`, `segv=0`).

## Priority 2: Wave 53 Permissive C/C++ Win64 Suites (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w53`)

All five suites resolved every import (`unresolved=0`), ran with zero HLE errors (`hle_errors=0`), zero W^X violations (`wx_violations=0`), and zero leaked COM objects (`live_com_leaked=0`):

- **Official `quickjs-ng/quickjs` (MIT, rev `664effe`)**:
  - Compiled `qjs.exe` (`dtoa.c`, `libregexp.c`, `libunicode.c`, `quickjs.c`, `quickjs-libc.c`, `gen/repl.c`, `gen/standalone.c`, `qjs.c`).
  - Initially caught two missing UCRT imports: `api-ms-win-crt-filesystem-l1-1-0.dll!_rmdir` and `api-ms-win-crt-runtime-l1-1-0.dll!_beginthread`.
  - After adding both exports, `qjs.exe quickjs_conformance.js` passed **59/59** ES2023 checks covering BigInt, TypedArrays/DataView, RegExp (named groups, lookbehind, Unicode property escapes), Proxy/Reflect, JSON reviver/replacer, closures/private class fields/generators, ES2023 Array methods (`findLast`, `toSorted`, `toReversed`, `toSpliced`, `with`), Error stack traces, Map/Set/Symbol, and Promises/async/await (`exit_code=0`, `imports=146 (hle=12 host=132 unresolved=0)`, `hle_calls=1313`, `hle_errors=0`, `live_com_leaked=0`, `wall=102.73ms`).
- **Official `aiekick/ImGuiFileDialog` (MIT, rev `badc2be`) + Dear ImGui 1.91.9 (MIT, rev `97428e8`)**:
  - Built both `imguifiledialog_dx11.exe` (`D3D11`) and `imguifiledialog_dx12.exe` (`D3D12`) browsing the real `sandbox/` directory (`audio/`, `data/`, `src/`, `quickjs_conformance.js`, `README.txt`) with warm light theme, filter dropdown, file sizes, timestamps, and live `FILE PREVIEW` side pane.
  - Both captured crisp `1280x720` PNGs with **bit-exact D3D11 vs D3D12 visual parity** (`sha256=d2c559a994c9c904 == d2c559a994c9c904`), verified visually via `read_file` (`dx11`: `wall=617.17ms`, `hle_calls=3920`; `dx12`: `wall=637.53ms`, `hle_calls=3844`; both `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).
- **Official `libexpat/libexpat` 2.11.0 (MIT, rev `f84d8f1`)**:
  - Compiled `xmlparse.c`, `xmlrole.c`, `xmltok.c`, `xcs.c`, `random_rand_s.c` into `expat_conformance.exe`.
  - Passed **21/21** SAX streaming checks covering full/1-byte/7-byte chunking, namespaces, CDATA, entities, UTF-8 text, comments, PIs, 128-level nesting, malformed XML rejection, and entity-expansion bomb rejection (`exit_code=0`, `hle_calls=1177`, `hle_errors=0`, `live_com_leaked=0`, `wall=63.70ms`).
- **Official `nodejs/llhttp` 9.5.0 (MIT, `release` branch rev `ef74aca5`)**:
  - Compiled pre-generated `api.c`, `http.c`, `llhttp.c` into `llhttp_conformance.exe`.
  - Fixed a 1-byte streaming header accumulation bug in our test harness (`on_hdr_field` / `on_hdr_val`).
  - Passed **17/17** HTTP/1.1 checks covering GET/POST/PUT/DELETE, chunked transfer encoding with pause/resume, pipelined keep-alive requests, HTTP responses with trailers, malformed version/Content-Length/URL rejection, and WebSocket upgrade detection (`exit_code=0`, `hle_calls=9`, `hle_errors=0`, `live_com_leaked=0`, `wall=65.56ms`).
- **Official `mackron/dr_libs` (MIT-0 / Public Domain, rev `dfbebc3`)**:
  - Compiled `dr_wav.h`, `dr_flac.h`, and `dr_mp3.h` into `dr_libs_conformance.exe`.
  - Passed **26/26** codec checks covering 48 kHz stereo PCM16 and IEEE Float32 WAV write/read roundtrips and random seeking, FLAC decode equality vs WAV and exact seeking, MP3 decode RMS/correlation and seeking, and corrupt stream rejection (`wav_rms=0.0331`, `mp3_rms=0.0314`, `wav_frames=28800`, `flac_frames=28800`, `mp3_frames=28800`, `exit_code=0`, `hle_calls=192040`, `hle_errors=0`, `live_com_leaked=0`, `wall=279.52ms`).

## New UCRT Exports Added

- **`crates/al-hle/src/win64_os_ext/bgfx_wgpu_100.rs` & `crates/al-hle/src/win64_os_ext/mod.rs`**:
  - Added `msvcrt.dll` / `ucrtbase.dll!_rmdir` (`hle_crt_rmdir`, covering `api-ms-win-crt-filesystem-l1-1-0.dll!_rmdir`) matching `hle_crt_wrmdir` with sandbox VFS resolution, mount-root deletion guard, and `errno` mapping.
  - Extended `bgfx_msvcrt_sandboxed_wmkdir_wremove_wrmdir` (headless-CI-safe, holds `lock_global_os_ext_for_test()`) to verify `_rmdir` success, `ENOENT`, root-deletion rejection (`EACCES`), and traversal rejection (`EACCES`).
- **`crates/al-runtime/src/linux64_exec.rs`, `symbol_table.rs`, & `external_exec.rs`**:
  - Added `msvcrt.dll` / `ucrtbase.dll!_beginthread` (`hle_crt_beginthread`, covering `api-ms-win-crt-runtime-l1-1-0.dll!_beginthread`) forwarding to `hle_create_thread` and returning `-1` on failure.
  - Registered `("msvcrt.dll", "_rmdir")` in the pre-emit HLE catalog and `"_beginthread"` in `external_exec.rs` classification.

## Scope & Files Changed

Strictly inside `crates/al-hle/`, `crates/al-runtime/`, and `docs/devlog/entries/0553_hle_parallel_sigsegv_fix_and_wave53_quickjs_filedialog.md`:
- `crates/al-hle/src/win64_os_ext/` (`alacritty_ext.rs`, `bgfx_wgpu_100.rs`, `cli_batch24_ext.rs`, `engine_ui_sys.rs`, `godot_batch3.rs`, `godot_user32_batch6.rs`, `godot_user32_final_a_m.rs`, `godot_user32_final_n_z.rs`, `kernel32_rsrc.rs`, `mod.rs`, `secur32_ext.rs`, `ucrt_cli_ext.rs`, `userenv_net_ext.rs`, `version_rsrc.rs`, `wininet_ext.rs`, `wintrust_ext.rs`, `xinput_ext.rs`)
- `crates/al-runtime/src/` (`external_exec.rs`, `linux64_exec.rs`, `linux64_exec/symbol_table.rs`)
- `docs/devlog/entries/0553_hle_parallel_sigsegv_fix_and_wave53_quickjs_filedialog.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 53 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- |
| `qjs.exe` (`quickjs_conformance.js`) | QuickJS-NG (`664effe`, MIT) C | console | `102.73ms` | N/A | PASS (`passed=59 failed=0`, `unresolved=0`) |
| `imguifiledialog_dx11.exe` | ImGuiFileDialog (`badc2be`, MIT) + ImGui 1.91.9 D3D11 | `1280x720` | `617.17ms` | `d2c559a994c9c904` | PASS (`presented=12`, `live_com_leaked=0`) |
| `imguifiledialog_dx12.exe` | ImGuiFileDialog (`badc2be`, MIT) + ImGui 1.91.9 D3D12 | `1280x720` | `637.53ms` | `d2c559a994c9c904` | PASS (bit-exact vs D3D11, `presented=12`) |
| `expat_conformance.exe` | libexpat 2.11.0 (`f84d8f1`, MIT) C | console | `63.70ms` | N/A | PASS (`checks=21 fail=0`, `unresolved=0`) |
| `llhttp_conformance.exe` | llhttp 9.5.0 (`ef74aca5`, MIT) C | console | `65.56ms` | N/A | PASS (`checks=17 fail=0`, `unresolved=0`) |
| `dr_libs_conformance.exe` | dr_libs (`dfbebc3`, MIT-0 / PD) C | console | `279.52ms` | N/A | PASS (`checks=26 fail=0`, `unresolved=0`) |

## Regression Re-Verification (10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-52). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-52). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=455.58ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-52). |
| `sqlite3_win32_browser.exe` | PASS | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-52). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=519.23ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-52). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=566.02ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-52). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=272.49ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-52). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=448.06ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-52). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=556.80ms`, `sha256=479f219e8cf59669` (visually inspected via `read_file`). |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=306.05ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt`: PASS
- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle --lib --quiet` (10 consecutive default-parallel runs): PASS (10/10, `1025` passed, `0` failed, `1` ignored, `fail=0`, `segv=0`)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- Wave 53 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w53`): `378M`
- Disk usage: WSL `/` `89G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.4G` free)
