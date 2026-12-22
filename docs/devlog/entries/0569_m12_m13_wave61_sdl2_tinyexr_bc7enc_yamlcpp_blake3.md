# Entry 0569: Wave 61 Compatibility (SDL2 D3D11/Audio, TinyEXR HDR, bc7enc_rdo BC7, yaml-cpp C++17 EH, BLAKE3 SIMD)

Date: 2026-12-22
Branch: `entry569-m12-m13-wave61-sdl2-tinyexr-bc7enc-yamlcpp-blake3` (base `ee95a1e`)

## Summary

Wave 61 cross-compiled and ran five permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `sdl2_dx11_audio_app.exe` (`libsdl-org/SDL` 2.32.10, Zlib): Reuses the cached `SDL2-2.32.10` MinGW dev package (`w43`) to open a hardware `direct3d11` renderer via `SDL_CreateWindow` + `SDL_CreateRenderer`, upload a procedural 128x128 RGBA checkerboard-gradient texture (`SDL_CreateTexture`), draw rotated and flipped quads (`SDL_RenderCopyEx`), draw a 24-segment radial color fan with `SDL_RenderGeometry`, and queue live stereo `AUDIO_F32` PCM frames to `SDL_OpenAudioDevice` (`48000 Hz`, 2 ch).
- `tinyexr_hdr_viewer.exe` (`syoyo/tinyexr` `1377834`, v3.5.0 pure-C11 API, BSD-3): Compiles official `include/exr.h` + `src/*.c` with vendored `miniz` and `tinyexr_zstd`, writes and reads back both float32 (`EXR_PIXEL_FLOAT`) and float16 (`EXR_PIXEL_HALF`) ZIP-compressed OpenEXR HDR images (peak radiance `11.165`), verifies zero bit mismatches across every channel on both round-trips, applies ACES filmic tone-mapping plus sRGB gamma, and draws three exposure panels (`1.0x` float32, `0.35x` float16, `2.2x` float16) via Win32 GDI `StretchDIBits`.
- `bc7enc_viewer.exe` (`richgel999/bc7enc_rdo` `b943862`, MIT): Compiles official `bc7enc.cpp` + `bc7decomp.cpp`, encodes a colorful `256x192` RGBA test pattern into 3072 real 16-byte BC7 blocks (`49152` bytes total), decodes every block back via `bc7decomp::unpack_bc7`, achieves `51.00 dB` RGB PSNR (`max_err=7`), and renders original vs BC7-decoded side-by-side plus a 12x amplified difference strip via Win32 GDI `StretchDIBits`.
- `yamlcpp_test.exe` (`jbeder/yaml-cpp` `fce6a3c`, MIT): Compiles official C++17 `yaml-cpp` sources and checks nested maps/sequences, YAML anchors/aliases, `YAML::Emitter` round-trips, `as<T>()` conversions (`int`, `double`, `bool`, `std::string`, `std::vector`), and C++ exception handling (`YAML::TypedBadConversion<int>` / `YAML::BadConversion`, `YAML::ParserException`, and catch-and-rethrow) across LLVM `libunwind`.
- `blake3_test.exe` (`BLAKE3-team/BLAKE3` `3d2992d`, CC0/Apache-2.0): Compiles official C `blake3.c` + `blake3_dispatch.c` + `blake3_portable.c` with the official `windows_gnu.S` SIMD assembly files (`SSE2`, `SSE4.1`, `AVX2`, `-DBLAKE3_NO_AVX512`), verifying 13 official test vector lengths (`0` through `102400` bytes) across standard chunked streaming, keyed hashing, derive-key mode, and 32-byte vs 64-byte XOF truncation.

All five programs passed out of the box with `exit_code=0`, `hle_errors=0`, and `live_com_leaked=0`. No changes were needed in `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, or `Cargo.lock` (0 external crates).

## Wave 61 Results

All builds and outputs are stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w61/`. Cached `SDL2-2.32.10` (`w43`) was reused directly.

| App (Upstream / Stack) | License | Backend | Result | Capture SHA-256 | Key Output |
|---|---|---|---|---|---|
| `sdl2_dx11_audio_app.exe` (`SDL2 2.32.10`) | Zlib | SDL2 `direct3d11` + `AUDIO_F32` queue | PASS (`exit_code=0`) | `c63e0cd5d92a0b1e` | `renderer=direct3d11`, `audio_ok=1` (`48000 Hz`, 2 ch), `pushes=12`, `pushed_bytes=98304`, `queued_after=98304`, `presented=12`, `blits=12`, `quad_fallbacks=0`, `pso_compiled=3`, `hle_errors=0`, `live_com_leaked=0` |
| `tinyexr_hdr_viewer.exe` (`syoyo/tinyexr` `1377834`) | BSD-3 | TinyEXR 3.5.0 C11 + Win32 GDI | PASS (`exit_code=0`) | `cbae7ab496ad8b72` | `ver=3.5.0`, `size=256x192`, `max_hdr=11.165`, `f32_mismatches=0`, `f16_mismatches=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `bc7enc_viewer.exe` (`richgel999/bc7enc_rdo` `b943862`) | MIT | BC7 encode/decode + Win32 GDI | PASS (`exit_code=0`) | `87dd3fbe538ee845` | `size=256x192`, `blocks=3072`, `decoded=3072`, `bc7_bytes=49152`, `psnr_db=51.00`, `max_err=7`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `yamlcpp_test.exe` (`jbeder/yaml-cpp` `fce6a3c`) | MIT | C++17 static + LLVM `libunwind` EH | PASS (`exit_code=0`) | n/a | `passed=15 failed=0` (`BadConversion`, `ParserException`, and rethrow caught), `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `blake3_test.exe` (`BLAKE3-team/BLAKE3` `3d2992d`) | CC0/Apache-2.0 | C + SSE2/SSE4.1/AVX2 GNU ASM | PASS (`exit_code=0`) | n/a | `cases=13 max_len=102400 passed=52 failed=0`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |

### Visual Inspection Notes

All three graphical captures were inspected directly:

- `sdl2_dx11_audio_app.png`: Shows three crisp textured checkerboard-gradient quads (flat, rotated, and horizontally flipped) on the top left, a smooth rainbow radial starburst from `SDL_RenderGeometry` on the top right, and dual L/R harmonic waveform traces over 32 gradient level bars in the bottom panel.
- `tinyexr_hdr_viewer.png`: Shows three clean ACES tone-mapped HDR panels over a dark slate frame: the large float32 panel at `1.0x` exposure on the left (glowing sun disc, cyan and magenta orbs, ground checkerboard, bottom luminance ramp), the `0.35x` float16 highlight panel on the top right, and the `2.2x` float16 shadow-lift panel on the bottom right.
- `bc7enc_viewer.png`: Shows original (left) and BC7-decoded (right) images that are visually indistinguishable at `51.00 dB` PSNR (smooth concentric rings, sharp palette blocks, crisp white diagonal stripe, yellow-navy checkerboard), with a low-level 12x amplified difference strip along the bottom.

### Build Notes

- The current `syoyo/tinyexr` revision (`1377834`) uses the pure-C11 v3.5.0 modular layout (`include/exr.h` + `src/*.c`) and links cleanly with `deps/miniz/miniz.c`, `deps/zstd/tinyexr_zstd.c`, `exr_fpnge.c`, and `exr_jxl.c` / `exr_jxl_api.c` (GPU/CUDA/Vulkan and NEON files excluded).
- `bc7enc_rdo` revision `b943862` ships `bc7decomp.cpp` and `bc7decomp.h` (C++ `bc7decomp` namespace) alongside `bc7enc.cpp`.
- `BLAKE3` official `test_vectors/test_vectors.json` spans lengths from `0` up to `102400` bytes; `gen_blake3_test.py` embeds 13 representative lengths directly from that file, and the `windows_gnu.S` SIMD assembly files assemble cleanly with `zig cc -target x86_64-windows-gnu`.

## Standard 10 Desktop & Audio Regressions

Re-ran using `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 60 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 60 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `1468000ad67dd0f9` | `hle_errors=0`, `live_com_leaked=0`, `wall=1104.99ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 05s`, 0 warnings)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.03s`)
- `cargo test -p al-hle --lib -q`: PASS (`1035 passed; 0 failed; 1 ignored`, `11.03s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: PASS (`1146 files scanned`)
- `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
