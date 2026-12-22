# Entry 561: Wave 58 Verification (Media Foundation MP4 A/V, Direct2D/DirectWrite Studio, OpenJPEG, Snappy, c-ares)

## Summary

Wave 58 verifies end-to-end Win64 Media Foundation MP4 video and audio decoding, a combined Direct2D and DirectWrite native Win32 studio window, and three established open-source permissive C/C++ libraries cross-compiled to `x86_64-windows-gnu` with Zig 0.15.2 under `al-run --exec`:

- **Media Foundation MP4 A/V (`mf_mp4_av_viewer.exe`)**: real `ffmpeg`-generated `sample.mp4` (`320x240`, 15 fps, 1.2s, H.264 Baseline `yuv420p` + AAC-LC stereo 48 kHz, 29 KiB, `+faststart`). Called `MFStartup`, `MFCreateSourceReaderFromURL`, `GetNativeMediaType`, `SetCurrentMediaType` (RGB32 video + PCM audio), `ReadSample`, `ConvertToContiguousBuffer`, and `IMFMediaBuffer::Lock`/`Unlock`, blitted decoded frames via GDI `StretchDIBits`, and submitted decoded PCM samples to WinMM `waveOut*`. Result: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=995.26ms`. Decoded 8 video frames (`320x240`, `nb=69438` non-black pixels, `ts=4666666`) and 12 audio frames (`49152 B`, `48000Hz/2ch`, `waveOut=1`). Visual inspection of `mf_mp4_av_viewer.png` confirmed crisp decoded testsrc color bars, rainbow ramp, and frame digit.
- **Direct2D + DirectWrite + Menus + StatusBar (`win32_d2d_dwrite_studio.exe`)**: combined `ID2D1Factory`, `ID2D1HwndRenderTarget` (linear and radial gradient brushes, solid brushes, rectangles, rounded rects, ellipses, strokes), `IDWriteFactory` + `IDWriteTextFormat` (`DrawText`), native Win32 menus (`CreateMenu`, `AppendMenuW`, `SetMenu`), and a `comctl32` StatusBar. Result: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=598.29ms` (`paints=4 menu_ok=1 status_ok=1 title_fmt=1 body_fmt=1`). Visual inspection of `--capture` PNG (`760x519, non_black_px=394440`) confirmed smooth linear and radial gradients, crisp anti-aliased typography, rounded cards, and color swatches.
- **OpenJPEG 2.5.3 (`openjpeg_viewer.exe`, BSD-2, `uclouvain/openjpeg`)**: Go was not installed in WSL, so per wave rules we built official OpenJPEG 2.5.3 instead. Encoded and decoded a `256x192` RGB test pattern using lossless 5/3 JPEG2000 wavelets (`10770 B` compressed) and presented source vs. decoded side-by-side via GDI `StretchDIBits`. Result: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=1032.53ms`, `max_diff=0 (EXACT)`. Visual inspection confirmed pixel-identical source and decoded images.
- **Snappy 1.2.2 (`snappy_test.exe`, BSD-3, `google/snappy`)**: tested repetitive text (`108820 -> 5285 B`, 4.9% ratio), empty input, 256 KiB multi-block patterned data, 64 KiB incompressible pseudo-random data, corrupt-input rejection, and the C API. Result: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=132.53ms`, `pass=10 fail=0`.
- **c-ares 1.34.5 (`cares_dns_test.exe`, MIT, `c-ares/c-ares`, 89 compiled objects)**: verified offline RFC 1035 DNS wire-format query construction and reply parsing via `ares_create_query`, `ares_parse_a_reply`, `ares_parse_aaaa_reply`, `ares_parse_txt_reply`, and `ares_parse_srv_reply`. Result: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=138.44ms`, `pass=8 fail=0`.

## Visual Follow-Up Notes

Inspecting both capture paths for `win32_d2d_dwrite_studio.exe` surfaced an existing composition gap (no code changes made in this entry):
- `--capture` reads `d2d1_com::last_hwnd_frame()` and produces the full Direct2D + DirectWrite canvas.
- `AL_GDI_CAPTURE_PATH` shows only the native Win32 frame and bottom StatusBar, because `d2d1_com::publish_hwnd_frame` does not yet composite the `ID2D1HwndRenderTarget` surface onto the GDI window framebuffer, and Win32 menu bars (`File / View / Help`) are not yet drawn in `gdi_framebuffer`.

## 10 Standard Desktop & Audio Regressions

All 10 regressions matched baseline behavior under `al-run` (`LIBGL_ALWAYS_SOFTWARE=1`):

- `7zFM`: `sha256=a33a16ffb6d066dc` (45s message-loop timeout after capture)
- `Notepad3`: `sha256=1039bcb503800e46` (45s message-loop timeout after capture)
- `CactusViewer`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=17`, `sha256=1dd7182b09092002`
- `sqlite3_win32_browser`: `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec`
- `comctl32_inspector`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=afacc6e5f831f0f8`
- `d3d12_imgui_workstation`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=df4839aa9cb1db58`
- `d3d12_mesh_shader_scene`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=4ec3ecd37ed86011`
- `d3d12_dxr_pipeline_scene`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=3556f49e175bcc01`
- `zig_mt_workstation`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `sha256=fd8632e0716656ce`
- `audio_decoders_probe`: `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`

## Code Changes & Verification

No changes to `crates/al-hle/`, `crates/al-runtime/`, `Cargo.toml`, or `Cargo.lock` were needed (all five Wave 58 apps ran cleanly with zero unresolved imports and zero HLE errors).
All cloned sources, build scripts, compiled binaries, and PNG captures are stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w58`.
