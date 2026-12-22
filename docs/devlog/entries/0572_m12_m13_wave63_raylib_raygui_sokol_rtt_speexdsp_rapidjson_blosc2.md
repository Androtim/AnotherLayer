# Entry 0572: Wave 63 Compatibility (Raylib+raygui 3D Inspector, Sokol D3D11 Offscreen RTT, SpeexDSP Audio, RapidJSON, c-blosc2)

Date: 2026-12-22
Branch: `entry572-m12-m13-wave63-raylib-raygui-sokol-rtt-speexdsp-rapidjson-blosc2` (base `623141b`)

## Summary

Wave 63 cross-compiled and ran five established, permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 / Mesa `llvmpipe` on Wayland):

- `raylib_raygui_inspector.exe` (`raysan5/raylib` 5.5, Zlib + `raysan5/raygui`, Zlib): Reuses the cached `raylib 5.5` (`w55`) and `raygui` (`w45`) trees to draw a live 3D perspective scene (grid, pedestal, central tower, sphere, column, accent cubes, and wireframe overlays) paired with a docked `raygui` inspector panel (`GuiPanel`, `GuiGroupBox`, `GuiSliderBar`, `GuiCheckBox`, `GuiProgressBar`, `GuiStatusBar`) over Win32 and WGL/OpenGL.
- `sokol_offscreen_rtt_dx11.exe` (`floooh/sokol`, Zlib): Reuses the cached `sokol_gfx.h` (`w54`) tree with the modern attachment view API (`sg_make_image` with `color_attachment` and `depth_stencil_attachment`, `sg_make_view`) to render a lit 3D cluster into an offscreen `512x512` RGBA8 + Depth target, then sample that offscreen texture onto three lit 3D cubes in the main swapchain pass.
- `speexdsp_audio_test.exe` (`xiph/speexdsp` `7a15878`, BSD-3): Compiles `libspeexdsp/resample.c` statically (floating-point polyphase resampler, quality 7), resamples a stereo 44.1 kHz sine tone (`440 Hz` left / `660 Hz` right) to 48 kHz, up to 96 kHz, and back to 48 kHz, verifies SNR above 65 dB at every stage (measured `116.27 dB` to `121.11 dB`), and submits `19200` bytes of resampled stereo 16-bit PCM through WinMM `waveOutOpen`/`PrepareHeader`/`Write`/`Reset`/`UnprepareHeader`/`Close`.
- `rapidjson_test.exe` (`Tencent/rapidjson` `297637b`, MIT): Compiles header-only `rapidjson` with `-msse4.2 -DRAPIDJSON_SSE42`, exercising DOM parse/mutate/stringify, in-situ parsing, SAX streaming reader/writer, JSON Pointer queries and writes, JSON Schema validation (accepting a valid document and rejecting an invalid document), and a 1000-object array parse.
- `blosc2_test.exe` (`Blosc/c-blosc2` `9f8723d`, BSD-3, reusing cached `lz4` headers/sources from `w45`): Compiles C `c-blosc2` (`blosclz`, generic byte-shuffle, generic bit-shuffle, `b2nd`, `schunk`, and `win32/threading.c` worker threads with `nthreads=4`), verifying exact byte round-trips on a 1 MiB `int32_t` array across no-shuffle, byte-shuffle, bit-shuffle, and a 4-chunk super-chunk.

All five programs passed with `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, and `unresolved=0`. No code changes were needed in `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, or `Cargo.lock` (0 external crates).

## Wave 63 Results

All builds and outputs are stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w63/`. Cached `raylib 5.5` (`w55`), `raygui` (`w45`), `floooh/sokol` (`w54`), and `lz4` (`w45`) were reused directly.

| App (Upstream / Stack) | License | Backend | Result | Capture SHA-256 | Key Output |
|---|---|---|---|---|---|
| `raylib_raygui_inspector.exe` (`raylib 5.5` + `raygui`) | Zlib | Win32 + WGL/OpenGL | PASS (`exit_code=0`) | `90868cc3d2615a55` | `frames=5 yaw=54.0 wires=1 grid=1 pass=1`, `hle_calls=15353`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1452.59ms` |
| `sokol_offscreen_rtt_dx11.exe` (`floooh/sokol`) | Zlib | D3D11 offscreen RTT (`512x512` RGBA8 + Depth) + swapchain | PASS (`exit_code=0`) | `7b87b0c68d029af1` | `frames=7 rtt=512x512 valid=1`, `blits=7`, `quad_fallbacks=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=573.66ms` |
| `speexdsp_audio_test.exe` (`xiph/speexdsp` `7a15878`) | BSD-3 | Polyphase resampler + WinMM `waveOut` | PASS (`exit_code=0`) | n/a | `44.1k->48k snr=121.11dB`, `->96k snr=116.27dB`, `->48k snr=120.61dB`, WinMM `open=0 prep=0 write=0 reset=0 unprep=0 close=0 bytes=19200`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=152.87ms` |
| `rapidjson_test.exe` (`Tencent/rapidjson` `297637b`) | MIT | C++17 header-only (`-DRAPIDJSON_SSE42`) | PASS (`exit_code=0`) | n/a | `RAPIDJSON_SIMD=SSE42`, `passed=23 failed=0 big_bytes=39891`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=135.93ms` |
| `blosc2_test.exe` (`Blosc/c-blosc2` `9f8723d`) | BSD-3 | Multi-threaded (`nthreads=4`) `blosclz` + shuffle + `schunk` | PASS (`exit_code=0`) | n/a | `noshuffle 1.00x`, `byteshuffle 3.75x`, `bitshuffle 76.31x`, `SCHUNK chunks=4 nbytes=1048576 cbytes=280005 ratio=3.74x exact=1`, `passed=6 failed=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=162.13ms` |

### Visual Inspection Notes

Both graphical captures were inspected directly:

- `raylib_raygui_inspector.png`: Clean split layout with the 3D perspective viewport on the left (grid, pedestal, orange tower, blue sphere, purple column, rose cube, yellow monolith, and crisp wireframe overlays) and a light-theme `raygui` `Model Inspector` docked on the right (`Yaw=54`, `Pitch=28`, `Dist=11.5`, `Scale=1.00`, display flag checkboxes, `50%` progress bar at `Frame 5 / 10`, and bottom status bar).
- `sokol_offscreen_rtt_dx11.png`: Initial capture (`6160c91bb5fb8604`) confirmed offscreen RTT sampling across all three lit cubes, though double-Lambert shading made the inner faces dim and the hero cube touched the bottom edge. Lighting ambient terms were raised and the main camera was pulled back from `-5.0` to `-6.1`, producing the final capture (`7b87b0c68d029af1`) with clean margins and bright, readable offscreen 3D cube cluster textures on every face of the hero and flanking cubes.

### Build Notes

- `speexdsp` required `-I.../include/speex` in addition to `-I.../include` for `resample.c`.
- `c-blosc2` guards optional codecs with `#if defined(HAVE_ZSTD)` rather than `#if HAVE_ZSTD`, so `-DHAVE_ZSTD=0` was omitted. Linking also needed `blosc/b2nd.c`, `blosc/b2nd_utils.c`, `blosc/win32/threading.c`, and cached `lz4.c`/`lz4hc.c` from `w45`.

## Standard 10 Desktop & Audio Regressions

Re-ran using `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 62 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 62 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `7b96f7e3fca22f11` | `hle_errors=0`, `live_com_leaked=0`, `wall=638.16ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 00s`, 0 warnings)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.03s`)
- `cargo test -p al-hle --lib -q`: PASS (`1035 passed; 0 failed; 1 ignored`, `11.13s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: PASS (`1150 files scanned`)
- `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
