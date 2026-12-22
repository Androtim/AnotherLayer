# Entry 0557: Wave 55 Battle-Tested C/C++ Compatibility (OpenH264, Raylib 3D, SDL3 D3D11, tinyxml2, kuba--/zip)

Date: 2026-12-22
Branch: `entry557-m12-m13-wave55-h264-raylib-sdl-tinyxml2-zip` (base `cd865c7`)

## Summary

Wave 55 cross-compiled and ran five established, permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `cisco/openh264` (BSD-2) encoding and decoding an 8-frame 640x360 H.264 Annex-B video stream, converting planar YUV420 to BGRA, and presenting decoded frames into a Win32 GDI window via `StretchDIBits`
- `raysan5/raylib` 5.5 (Zlib) rendering a perspective 3D scene (grid, pedestal, cubes, wireframe sphere, cylinder, HUD overlay) through Win32 + WGL/OpenGL
- `libsdl-org/SDL` 3.4.22 (Zlib) creating a Win32 window and Direct3D 11 renderer to draw a gradient bar, checkerboard, vertex-colored rotating triangle, color swatches, and debug text
- `leethomason/tinyxml2` (Zlib) running C++ DOM parse, attribute/entity/CDATA queries, mutation, serialization, deep-copy, malformed-input rejection, and file save/load round-trip checks
- `kuba--/zip` (Unlicense, bundled `miniz`) creating, compressing, listing, CRC32-verifying, reading in memory, and extracting a multi-file ZIP archive (including a 16 KB binary payload and an empty file)

All five suites passed cleanly on the existing runtime with zero HLE errors and zero leaked COM objects. No changes to `crates/al-hle/`, `crates/al-runtime/`, or `Cargo.toml`/`Cargo.lock` were needed. All 10 standard desktop and audio regressions were also re-verified cleanly.

## Wave 55 Results

All new test repos were cloned and cross-compiled with `zig cc` / `zig c++` 0.15.2 (`-target x86_64-windows-gnu`) strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w55/`. Prebuilt MinGW-w64 packages for `raylib 5.5` and `SDL3 3.4.22` were reused from the existing WSL cache. (`lieff/minih264` `5d2b005` was also checked first, but it is encoder-only, so `cisco/openh264` was compiled directly for both Annex-B encoding and decoding.)

| App (Upstream Commit) | License | Backend / Stack | Result | Capture SHA-256 | Notes |
|---|---|---|---|---|---|
| `h264_viewer.exe` (`cisco/openh264` `d6f1960`) | BSD-2 | Win32 GDI (`StretchDIBits`) + full OpenH264 enc/dec (87 C++ objects) | PASS (`exit_code=0`, 8 frames decoded) | `892891287fcefc2a` | 640x360 Annex-B stream (`28802` bytes); `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `wall=1212.21ms` |
| `raylib_3d_scene.exe` (`raysan5/raylib` 5.5) | Zlib | Win32 + WGL/OpenGL | PASS (`exit_code=0`, 5 frames) | `b8a05dff70500398` | Perspective camera, grid, cubes, sphere, cylinder, HUD text + live FPS counter; `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `wall=713.36ms` |
| `sdl_renderer_app.exe` (`libsdl-org/SDL` 3.4.22) | Zlib | Win32 + Direct3D 11 (`SDL_CreateWindowAndRenderer`) | PASS (`exit_code=0`, 5 frames) | `37fd406465a8d1b8` | `backend=direct3d11`, `blits=5`, `quad_fallbacks=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=319.99ms` |
| `tinyxml2_test.exe` (`leethomason/tinyxml2` `8224e42`) | Zlib | Win64 console (C++17) | PASS (`26/26`, `exit_code=0`) | n/a | Parse, query, entity/CDATA, mutate, serialize (`535` bytes), `DeepCopy`, malformed reject, file round-trip; `hle_errors=0`, `unresolved=0`, `wall=82.18ms` |
| `zip_roundtrip_test.exe` (`kuba--/zip` `de93e26`) | Unlicense | Win64 console (C + miniz) | PASS (`45/45`, `exit_code=0`) | n/a | 4-entry archive (`uncomp=16587`, `comp=1358`), independent CRC32 match, in-memory read, `_mkdir` + `zip_extract` disk verification; `hle_errors=0`, `unresolved=0`, `wall=208.30ms` |

### Visual Inspection Notes

All three graphical captures (`h264_viewer.png`, `raylib_3d_scene.png`, and `sdl_renderer_app.png`) were inspected directly:

- `h264_viewer.png` shows the decoded 640x360 OpenH264 test frame with 8 sharp color bars, a smooth horizontal blue-green-red gradient strip, a moving white-bordered orange box, a crisp checkerboard strip, and a dark overlay banner showing resolution, frame count (`8/8`), encoded byte count (`28802`), and `GDI StretchDIBits`.
- `raylib_3d_scene.png` renders the full 3D perspective scene cleanly: dark slate pedestal on a crisp grid, coral center tower with white wireframe edges, blue wireframe sphere resting on top, purple cylinder, pink cube, amber-gold cube, green rear cube, top-left HUD box with camera coordinates, and green FPS readout in the top-right corner.
- `sdl_renderer_app.png` renders via SDL3's `direct3d11` backend with a smooth blue-to-red top gradient bar, gold-bordered blue/white checkerboard, rotating vertex-colored triangle with smooth interpolation, white divider lines, 6 saturated bottom color swatches, and crisp debug text.

### Test Harness Fixes (Outside Repo)

Three minor issues in the Wave 55 test build/harness scripts were fixed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w55/`:

- Split OpenH264 compiler include paths into decoder (`decoder/core/inc`, `decoder/plus/inc`) and encoder (`encoder/core/inc`, `encoder/plus/inc`, `processing/...`) flags so `#include "deblocking.h"` resolved to the right module header.
- Created the destination directory via `_mkdir("zip_extracted")` before calling `zip_extract` in `zip_roundtrip_test.c` (`kuba--/zip` expects the root extraction directory to exist and returns `ZIP_ENOFILE` otherwise).
- Copied `SDL_GetRendererName(renderer)` into a stack buffer before `SDL_DestroyRenderer(renderer)` in `sdl_renderer_app.c` so the final summary line prints `backend=direct3d11` cleanly after teardown.

## Standard 10 Desktop & Audio Regressions

Re-ran using `AL_RUN=/home/androtim/.cache/al-wsl-hle/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 54 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 54 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `e693df2782239f15` | `hle_errors=0`, `live_com_leaked=0`, `wall=535.86ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.03s`)
- `cargo test -p al-hle --lib -q`: PASS (`1026 passed; 0 failed; 1 ignored`, `11.52s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: run after writing this entry
- `cargo run -p xtask -- devlog-check`: run after writing this entry
