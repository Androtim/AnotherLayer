# Entry 0570: Wave 62 Compatibility (SDL2+GL3+ImGui FBO Editor, WinHTTP WebSocket E2E, libtiff, simdutf, Duktape)

Date: 2026-12-22
Branch: `entry570-m12-m13-wave62-sdl2-gl3-imgui-fbo-winhttp-ws-libtiff-simdutf-duktape` (base `43a5ebc`)

## Summary

Wave 62 cross-compiled and ran five established, permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 / Mesa `llvmpipe` on Wayland):

- `sdl2_imgui_gl3_editor.exe` (`libsdl-org/SDL` 2.32.10, Zlib + `ocornut/imgui` 1.91.9, MIT): Reuses the cached `SDL2-2.32.10` (`w43`) and `Dear ImGui 1.91.9` (`w53`) trees with `imgui_impl_sdl2` and `imgui_impl_opengl3` to open an OpenGL 3.3 Core context, render a lit 3D scene (rotating hero cube, pedestal slab, and two orbiting satellite cubes) into an offscreen FBO texture (`glGenFramebuffers`, `glFramebufferTexture2D`, `Depth24` renderbuffer), and embed that live 3D texture inside an ImGui viewport window alongside an inspector panel and bottom status log.
- `winhttp_ws_loopback_app.exe` (C++ Win64 guest exercising `winhttp.dll`): Exercises the real Win64 PE64 ABI for `WinHttpOpen`, `WinHttpConnect`, `WinHttpOpenRequest`, `WinHttpSetOption(WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET)`, `WinHttpSendRequest`, `WinHttpReceiveResponse`, `WinHttpWebSocketCompleteUpgrade`, `WinHttpWebSocketSend` (49-byte UTF-8 text and 4096-byte binary frames), `WinHttpWebSocketReceive`, and `WinHttpWebSocketClose` (status `1000`).
- `libtiff_viewer.exe` (`libtiff` 4.7.2, `55e34bd`, BSD-style permissive license): Compiles official `libtiff` C sources statically, writes a 2-page `256x192` RGBA TIFF (`COMPRESSION_NONE` on page 0 and `COMPRESSION_LZW` with `PREDICTOR_HORIZONTAL` on page 1, `203116` bytes total), reads both directories back via `TIFFReadRGBAImageOriented`, verifies zero pixel mismatches across both pages, and draws them side-by-side via Win32 GDI `StretchDIBits`.
- `simdutf_test.exe` (`simdutf/simdutf` `8b50f57`, Apache-2.0/MIT): Compiles the official amalgamated `simdutf.cpp` + `simdutf.h` (AVX2/Haswell + SSE4.2/Westmere + scalar fallback, `-DSIMDUTF_IMPLEMENTATION_ICELAKE=0`) and verifies UTF-8 validation (valid and invalid truncated, surrogate, and overlong inputs), UTF-8 <-> UTF-16LE, UTF-8 <-> UTF-32, UTF-16LE <-> UTF-32, Latin1 <-> UTF-8, and standard plus URL-safe Base64 round-trips up to 65536 bytes.
- `duktape_test.exe` (`svaarala/duktape` 2.7.0, MIT): Compiles the official amalgamated `duktape.c` + `duktape.h`, exercising `setjmp`/`longjmp` protected calls (`duk_peval_string` catching a thrown `RangeError`), C-to-JS native callbacks (`weightedSum`), `JSON.parse`/`JSON.stringify`, `RegExp` callback replacement, `ArrayBuffer`/`Uint8Array`/`Float32Array` views, and explicit `duk_gc` cycles.

All five programs passed with `exit_code=0`, `hle_errors=0`, and `live_com_leaked=0`. No code changes were required in `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, or `Cargo.lock` (0 external crates).

## Wave 62 Results

All builds and outputs are stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w62/`. Cached `SDL2-2.32.10` (`w43`) and `Dear ImGui 1.91.9` (`w53`) were reused directly.

| App (Upstream / Stack) | License | Backend | Result | Capture SHA-256 | Key Output |
|---|---|---|---|---|---|
| `sdl2_imgui_gl3_editor.exe` (`SDL2 2.32.10` + `ImGui 1.91.9`) | Zlib / MIT | OpenGL 3.3 Core + offscreen FBO + ImGui | PASS (`exit_code=0`) | `03ccfc108edb5af3` | `GL_VERSION=4.5 (Core Profile) Mesa 26.0.8`, `FBO_STATUS=0x8cd5 complete=1`, `frames=10`, `center_rgba=53,132,81,255`, `non_bg=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=852.45ms` |
| `winhttp_ws_loopback_app.exe` (Win64 `winhttp.dll` WebSocket) | First-party test | Pure-Rust WinHTTP RFC 6455 over OS TCP loopback | PASS (`exit_code=0`) | n/a | `WS_UPGRADE_OK=1`, text echo 49 B PASS, binary echo 4096 B PASS, close status `1000` PASS, `passed=5 failed=0`, server `echoed=2 got_close=1 close_code=1000`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=138.02ms` |
| `libtiff_viewer.exe` (`libtiff` 4.7.2, `55e34bd`) | BSD-style | Static `libtiff` + Win32 GDI | PASS (`exit_code=0`) | `9edf9de42d74a93a` | `pages=2 size=256x192 file_bytes=203116 p0_mismatches=0 p1_mismatches=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=274.38ms` |
| `simdutf_test.exe` (`simdutf` `8b50f57`) | Apache-2.0 / MIT | C++17 amalgamated (`haswell` AVX2) | PASS (`exit_code=0`) | n/a | `SIMDUTF_IMPL=haswell (Intel/AMD AVX2)`, `big_utf8_bytes=6144`, `passed=28 failed=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=157.82ms` |
| `duktape_test.exe` (`duktape` 2.7.0) | MIT | C amalgamated embedded JS + `setjmp`/`longjmp` | PASS (`exit_code=0`) | n/a | `ver=20700 passed=6 failed=0`, `hle_calls=23919`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=161.39ms` |

### Notable Runtime Finding

- In `winhttp_ws_loopback_app.exe`, an initial run with an in-process Winsock2 server thread returned `ERROR_WINHTTP_CANNOT_CONNECT` (`12029`) from `WinHttpSendRequest`. That happens because `winhttp.dll` (`crates/al-hle/src/win64_os_ext/winhttp_ext/transport.rs`) dials real OS `std::net::TcpStream` loopback sockets, whereas `ws2_32.dll` (`standalone_winsock` / `WinsockSandbox`) serves an in-process synthetic socket table. Passing `--port <N>` against a real host loopback RFC 6455 echo helper (`ws_echo_server.py`) exercised the full Win64 ABI WebSocket stack end-to-end with zero failures.

### Visual Inspection Notes

Both graphical captures were inspected directly:

- `sdl2_imgui_gl3_editor.png`: Clean light-theme Dear ImGui 1.91.9 editor layout showing the live offscreen 3D viewport (`FBO #1`, `640x480 RGBA8 + Depth24`, lit faceted hero cube, pedestal slab, and two orbiting satellite cubes over a dark slate background), right-hand Scene Inspector controls (`Yaw`, `Pitch`, `Orbiting satellites`, `Light dir`, `Material tint`, renderer string `llvmpipe (LLVM 21.1.8, 256 bits)`), and bottom status bar.
- `libtiff_viewer.png`: Clean Win32 GDI side-by-side comparison of Page 0 (`Uncompressed (0 err)`: radial gradient, coral ring, amber center, bottom checkerboard) and Page 1 (`LZW + Pred (0 err)`: six-color palette bar, navy/white checkerboard, cyan and gold diagonal cross, green-to-magenta ramp). Captions were shortened on the second run so both labels sit cleanly apart under their panels.

### Build Notes

- `libtiff` 4.7.2 compiled cleanly once `#include <inttypes.h>` was added to the local `tif_config.h` and `tiffconf.h` stubs for `PRIu32`/`PRIu64` format macros.
- `simdutf` amalgamation compiled cleanly with Zig 0.15.2 Clang using `-DSIMDUTF_IMPLEMENTATION_ICELAKE=0` (avoiding the Clang `evex512` inline error on AVX-512 paths while keeping AVX2/Haswell, SSE4.2/Westmere, and fallback active).

## Standard 10 Desktop & Audio Regressions

Re-ran using `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 61 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 61 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `fd8632e0716656ce` | `hle_errors=0`, `live_com_leaked=0`, `wall=642.52ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 03s`, 0 warnings)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.03s`)
- `cargo test -p al-hle --lib -q`: PASS (`1035 passed; 0 failed; 1 ignored`, `11.11s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: PASS (`1147 files scanned`)
- `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
