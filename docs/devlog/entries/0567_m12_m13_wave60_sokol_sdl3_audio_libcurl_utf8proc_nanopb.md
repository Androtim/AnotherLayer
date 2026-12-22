# Entry 0567: Wave 60 Compatibility (Sokol Instanced D3D11 + WASAPI, SDL3 D3D11 + Audio, libcurl, utf8proc, nanopb)

Date: 2026-12-22
Branch: `entry567-m12-m13-wave60-sokol-instanced-sdl3-audio-libcurl-utf8proc-nanopb` (base `447aadf`)

## Summary

Wave 60 cross-compiled and ran five permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `sokol_instanced_audio_dx11.exe` (`floooh/sokol`, Zlib): Reuses cached `sokol_gfx.h` (D3D11), `sokol_audio.h` (WASAPI), and `sokol_time.h` (`w54`) to render a textured, hardware-instanced 4x4 grid of 16 lit 3D cubes in a single `DrawIndexedInstanced` call (`sg_draw(0, 36, 16)`) with a dynamic per-instance buffer (`sg_write_buffer_transient`), a procedural 64x64 RGBA checkerboard texture + sampler, depth testing, and live stereo sine-wave audio frames pushed via `saudio_push`.
- `sdl3_audio_osc_dx11.exe` (`SDL3 3.4.22`, Zlib): Reuses cached `SDL3 3.4.22` (`w41`) to open both a hardware `direct3d11` renderer and an `SDL_OpenAudioDeviceStream` (`SDL_AUDIO_F32`, 48 kHz stereo), push synthesized harmonic waveform buffers via `SDL_PutAudioStreamData`, and render a live dual-channel oscilloscope trace plus 32-band DFT spectrum bars.
- `libcurl_loopback_test.exe` (`curl/curl` `9fd1c2a`, MIT): Cross-compiled HTTP-only static `libcurl` (`libcurl/8.24.1-DEV`, WinSock2, no external TLS or compression dependencies) and ran a multi-threaded WinSock2 loopback HTTP/1.1 server on `127.0.0.1:49152` verifying `GET /hello` (200 OK with custom request and response headers), `POST /echo` (200 OK with JSON body echo), `GET /headers` (200 OK with header callback capture), `GET /missing` (404 Not Found), and clean teardown.
- `utf8proc_test.exe` (`JuliaStrings/utf8proc` `f72a402`, MIT): Verified `utf8proc 2.12.0` (Unicode `18.0.0`) across `NFC`, `NFD`, `NFKC`, `NFKD`, `NFKC_Casefold`, `toupper`/`tolower`, stateful grapheme-cluster breaks, and character display width (`ASCII`, combining marks, CJK, and emoji).
- `nanopb_test.exe` (`nanopb/nanopb` `225560d`, Zlib): Verified Protocol Buffers wire-format encode/decode round-trips across varints (`uint32`, `int32`), zigzag `sint64` (negative and positive), `fixed32`, `double`, `bool`, `string`, nested submessage, repeated `uint32` array, both branches of a `oneof` union, and rejection of truncated wire bytes.

All five programs passed out of the box with `exit_code=0`, `hle_errors=0`, and `live_com_leaked=0`. No changes were needed in `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, or `Cargo.lock` (0 external crates).

## Wave 60 Results

All builds and outputs are stored strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w60/`. Cached `floooh/sokol` (`w54`) and `SDL3 3.4.22` (`w41`) were reused directly.

| App (Upstream / Stack) | License | Backend | Result | Capture SHA-256 | Key Output |
|---|---|---|---|---|---|
| `sokol_instanced_audio_dx11.exe` (`floooh/sokol`) | Zlib | D3D11 + WASAPI + `sokol_time` | PASS (`exit_code=0`) | `0de14cdcbd427ab5` | `instances=16`, `sg_valid=1`, `saudio_valid=1` (`44100 Hz`, 2 ch, `1024` frames), `audio_pushes=12`, `audio_frames=8192`, `presented=12`, `blits=12`, `quad_fallbacks=0`, `pso_compiled=1`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `sdl3_audio_osc_dx11.exe` (`SDL3 3.4.22`) | Zlib | SDL3 `direct3d11` + `SDL_AudioStream` | PASS (`exit_code=0`) | `c189efc09f15719c` | `renderer=direct3d11`, `audio_stream=1`, `audio_resumed=1` (`48000 Hz`, 2 ch, `F32`), `pushes=12`, `pushed_bytes=98304`, `queued=98304`, `presented=12`, `blits=12`, `quad_fallbacks=0`, `pso_compiled=2`, `hle_errors=0`, `live_com_leaked=0` |
| `libcurl_loopback_test.exe` (`curl/curl` `9fd1c2a`) | MIT | WinSock2 HTTP/1.1 (`libcurl/8.24.1-DEV`) | PASS (`exit_code=0`) | n/a | `passed=5 failed=0` (`GET /hello` 200, `POST /echo` 200, `GET /headers` 200, `GET /missing` 404, server handled 4), `ws2_32.dll=183`, `imports=159`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `utf8proc_test.exe` (`JuliaStrings/utf8proc` `f72a402`) | MIT | Win64 console (C) | PASS (`exit_code=0`) | n/a | `passed=15 failed=0` (`utf8proc 2.12.0`, Unicode `18.0.0`), `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |
| `nanopb_test.exe` (`nanopb/nanopb` `225560d`) | Zlib | Win64 console (C) | PASS (`exit_code=0`) | n/a | `passed=16 failed=0`, `encoded_bytes=122`, `unresolved=0`, `hle_errors=0`, `live_com_leaked=0` |

### Visual Inspection Notes

Both graphical captures (`1280x720`, `non_black_px=921600`) were inspected directly:

- `sokol_instanced_audio_dx11.png`: Shows all 16 textured, lit 3D cubes arranged in a 4x4 perspective grid (coral, amber, emerald, and blue rows) with crisp dark-bordered checkerboard textures, smooth wave heights and rotation angles, clean depth ordering, and no visual artifacts.
- `sdl3_audio_osc_dx11.png`: Shows a deep-slate dual-channel oscilloscope panel with grid lines, top L/R color badges, crisp cyan left and coral-amber right harmonic waveform traces, and a 32-band gradient spectrum bar panel with bright peak caps underneath.

### Build Notes

- The cached `sokol_gfx.h` revision uses the newer view/transient-buffer API (`sg_make_view`, `SG_BUFFER_USAGE.write_transient`, and `sg_write_buffer_transient`), and `sokol_instanced_audio_dx11.c` targets that API directly.
- `libcurl` was cross-compiled cleanly as a static Win64 library via CMake + `zig cc` with `-DHTTP_ONLY=ON` and linked with `-liphlpapi` (for `if_nametoindex`), `-lws2_32`, `-lbcrypt`, `-lcrypt32`, and `-ladvapi32`.
- The cloned `nanopb` revision uses the `1.0` API layout (`include/nanopb/`, `src/`, `PB_BIND(..., S|L)`, `pb_encode_ctx_t`, `pb_decode_ctx_t`, and `&TestPacket_msg`).

## Standard 10 Desktop & Audio Regressions

Re-ran using `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 59 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 59 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `d56aec75ea6d6476` | `hle_errors=0`, `live_com_leaked=0`, `wall=844.16ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`59.76s`, 0 warnings)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.04s`)
- `cargo test -p al-hle --lib -q`: PASS (`1035 passed; 0 failed; 1 ignored`, `11.10s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: PASS (`1144 files scanned`)
- `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
