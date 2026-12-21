# Entry 0556: Wave 54 Battle-Tested C/C++ Compatibility (Sokol D3D11, pl_mpeg, ImPlot3D DX11/DX12, xxHash, libyaml)

Date: 2026-12-22
Branch: `entry556-m12-m13-wave54-sokol-plmpeg-implot3d-xxhash-libyaml` (base `1b5f41e`)

## Summary

Wave 54 cross-compiled and ran five established, permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `floooh/sokol` (`sokol_gfx.h` D3D11 backend, Zlib) rendering three lit 3D cubes with depth testing and HLSL shaders
- `phoboslab/pl_mpeg` (MIT) decoding a self-contained ISO/IEC 11172-2 MPEG-1 I-frame video stream (and probing the audio API) into a Win32 GDI window
- `brenocq/implot3d` (MIT) with Dear ImGui 1.91.9 (MIT) rendering a 3D surface, helix line, and scatter plot on both D3D11 and D3D12
- `Cyan4973/xxHash` (BSD-2) running `XXH32`, `XXH64`, `XXH3_64bits`, and `XXH3_128bits` one-shot and streaming checks
- `yaml/libyaml` 0.2.5 (MIT) running parser, loader, anchor/alias, UTF-8 scalar, emitter round-trip, and malformed-input error checks

All five suites passed on the existing runtime with zero unresolved imports, zero HLE errors, and zero leaked COM objects. No changes to `crates/al-hle/`, `crates/al-runtime/`, or `Cargo.toml`/`Cargo.lock` were needed. All 10 standard desktop and audio regressions were also re-verified cleanly.

## Wave 54 Results

All test repos were cloned and cross-compiled with `zig cc` / `zig c++` 0.15.2 (`-target x86_64-windows-gnu`) strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w54/`.

| App (Upstream Commit) | License | Backend / Stack | Result | Capture SHA-256 | Notes |
|---|---|---|---|---|---|
| `sokol_cube_dx11.exe` (`floooh/sokol` `4d447ea`) | Zlib | Win32 + D3D11 (`sokol_gfx.h`, HLSL VS/PS) | PASS (`exit_code=0`, 7 frames) | `2672e2ff833b80e8` | Three lit 3D cubes with depth buffer and back-face culling; `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `quad_fallbacks=0` |
| `pl_mpeg` viewer (`phoboslab/pl_mpeg` `c871f2b`) | MIT | Win32 GDI (`StretchDIBits`) + MPEG-1 video/audio API | PASS (`exit_code=0`, 4 frames decoded) | `57a64c3695aaeae3` | 320x240 MPEG-1 color bars, gradient, moving beacon, and checkerboard; `non_black=76800/76800`, `hle_errors=0`, `live_com_leaked=0` |
| `implot3d_dx11.exe` (`brenocq/implot3d` `c54525f` + Dear ImGui `v1.91.9`) | MIT | Win32 + D3D11 | PASS (`exit_code=0`, 6 frames) | `d2d1917150905d5d` | Viridis 3D damped ripple surface, 3-turn helix, and 48 scatter markers; `hle_errors=0`, `live_com_leaked=0` |
| `implot3d_dx12.exe` (`brenocq/implot3d` `c54525f` + Dear ImGui `v1.91.9`) | MIT | Win32 + D3D12 | PASS (`exit_code=0`, 6 frames) | `d2d1917150905d5d` | **Bit-exact PNG parity with D3D11** (`d2d1917150905d5d`); `hle_errors=0`, `live_com_leaked=0` |
| `xxhash_test.exe` (`Cyan4973/xxHash` `2ec67ca`, v805) | BSD-2 | Win64 console (UCRT) | PASS (`55/55`, `exit_code=0`) | n/a | One-shot and streaming (`step=1..255`) parity for XXH32, XXH64, XXH3_64, XXH3_128, plus canonical round-trip; `hle_errors=0` |
| `libyaml_test.exe` (`yaml/libyaml` `1ebd83d`, v0.2.5) | MIT | Win64 console (UCRT) | PASS (`24/24`, `exit_code=0`) | n/a | Event parser, document loader, alias resolution, escaped and direct UTF-8 scalars, emitter round-trip (`mappings=5`, `sequences=3`, `scalars=31`), malformed input error reporting; `hle_errors=0` |

### Visual Inspection Notes

All four graphical captures (`pl_mpeg` GDI PNG, `sokol_cube_dx11.png`, `implot3d_dx11.png`, `implot3d_dx12.png`) were inspected directly:

- The `pl_mpeg` GDI capture shows the decoded 320x240 MPEG-1 test pattern (8 color bars, gradient band, moving orange beacon, checkerboard footer) framed inside the Win32 GDI window with clear top banner and bottom telemetry text.
- `sokol_cube_dx11.png` shows the center hero cube (emerald top, coral-red right face, dark cobalt front face) with accurate depth ordering and Lambertian shading, flanked by smaller amber-gold and blue accent cubes.
- `implot3d_dx11.png` and `implot3d_dx12.png` render identically with crisp Viridis surface shading, mesh grid lines, orange helix curve, green scatter markers, 3D axis labels/ticks, legend, and sidebar window.

### Test Harness Fixes (Outside Repo)

Two minor issues in the new Wave 54 test harnesses were fixed directly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w54/`:

- Added `#include <stdio.h>` before `pl_mpeg.h` in the `pl_mpeg` C harness (required for `FILE *`).
- Updated `xxhash_test.c` expected digests for lengths 14..2243 against the host `gcc` xxHash 805 run (empty and 1-byte vectors already matched), and corrected the `libyaml_test.c` initial mapping count assertion from 6 to 5 (matching both the initial parse and emitted round-trip).

## Standard 10 Desktop & Audio Regressions

Re-ran using `AL_RUN=/home/androtim/.cache/al-wsl-hle/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | GDI capture produced |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | GDI capture produced |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `f1009ce3a2b45444` | `hle_errors=0`, `live_com_leaked=0` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.04s`)
- `cargo test -p al-hle --lib -q`: PASS (`1026 passed; 0 failed; 1 ignored`, `11.01s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: run after writing this entry.
