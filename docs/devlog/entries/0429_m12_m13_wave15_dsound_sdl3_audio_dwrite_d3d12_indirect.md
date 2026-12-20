# Entry 0429: M12+M13 Wave 15 (DirectSound/DSOUND.DLL + SDL3 Audio, DirectWrite Rich Typography, and GPU-Driven D3D12 ExecuteIndirect Particles)

Date: 2026-12-20
Branch: `entry429-m12-m13-wave15-dsound-sdl3-audio-dwrite-d3d12-indirect` (base `00d41c0`)

## Summary

Wave 15 closes the Entry #424 SDL3 audio blocker by adding a built-from-scratch `dsound.dll` HLE implementation backed by the existing cross-platform `AudioSink`, upgrades DirectWrite + Direct2D rich typography (`SetDrawingEffect`/`GetDrawingEffect`, `DrawUnderline`/`DrawStrikethrough`, per-line font metric height/baseline expansion, oblique slant simulation) alongside a `GetWindowTextW`/`GetWindowTextLengthW` fallback that fixes `libui-ng` `uiForm` label sizing, validates a native Win64 **D3D12 GPU-driven compute -> barrier -> `ExecuteIndirect` 256-particle galaxy scene** live on Lavapipe/Wayland, and re-verifies all 12 existing Wayland regression apps.

Only files under `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were edited. Zero external crates were added, and `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `Cargo.lock` were untouched.

## Changes Landed

1. **DirectSound (`dsound.dll`) COM HLE + SDL3 Audio (`crates/al-hle/src/audio_dsound.rs`, `crates/al-hle/src/lib.rs`, `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Added `dsound.dll` to synthetic HMODs and wired `DirectSoundCreate`, `DirectSoundCreate8`, `DirectSoundCaptureCreate`, `DirectSoundCaptureCreate8`, `DirectSoundEnumerateW/A`, `DirectSoundCaptureEnumerateW/A`, and `GetDeviceID` into `symbol_table.rs` (removing the superseded duplicate `dsound.dll!DirectSoundCreate` stub entry).
   - Implemented Win64 COM vtables for `IDirectSound8`, `IDirectSoundBuffer8`, `IDirectSoundCapture8`, and `IDirectSoundCaptureBuffer8` covering `CreateSoundBuffer`, `DuplicateSoundBuffer`, `SetCooperativeLevel`, `GetCaps`, `GetFormat`/`SetFormat`, `GetVolume`/`SetVolume`, `GetPan`/`SetPan`, `GetFrequency`/`SetFrequency`, `Lock` (including circular wrap-around), `Unlock`, `Play`, `Stop`, `GetCurrentPosition`, `SetCurrentPosition`, `GetStatus`, `Restore`, `SetFX`, `AcquireResources`, and `GetObjectInPath`.
   - Connected playback buffers directly to `open_default_audio_sink()`, decoding submitted PCM/IEEE float chunks through `decode_pcm_to_f32` and `mix_to_stereo_48k` with wall-clock cursor pacing and atomic live COM object tracking (0 leaks).
   - Verified existing `audio_wasapi` (`guest_wasapi`) Core Audio `MMDeviceEnumerator` endpoint discovery tests continue to pass on Linux.
   - Added optional `AL_DSOUND_TRACE` diagnostics to confirm live SDL3 buffer creation, audio sink opening, and PCM chunk submission.
   - Added pure-Rust unit tests (cross-platform, Windows and Linux safe): `dsound_get_device_id_maps_defaults_and_passthrough` and `dsound_create_buffer_lock_unlock_play_stop_no_leaks`.

2. **DirectWrite + Direct2D Rich Typography (`crates/al-hle/src/dwrite_com.rs`, `crates/al-hle/src/d2d1_com.rs`)**
   - Fixed mixed font-size vertical collision in `TextLayoutState::recompute_layout` by factoring every non-newline cluster's scaled font `ascent`, `descent`, and `line_gap` into per-line height and baseline calculations (previously only inline objects expanded line height).
   - Implemented `IDWriteTextLayout::SetDrawingEffect` (slot 38) and `GetDrawingEffect` (slot 53) with proper `ComRefPtr` refcounting, replacing the prior no-op/null handlers.
   - Updated `dw_tl_draw_impl` to split glyph runs on drawing-effect and oblique-simulation changes, forward `clientDrawingEffect` to `DrawGlyphRun` and `DrawInlineObject`, and invoke optional `IDWriteTextRenderer::DrawUnderline` (slot 7) and `DrawStrikethrough` (slot 8) callbacks with `DwriteUnderline` / `DwriteStrikethrough` metrics (null-guarded for minimal custom renderers) and baseline-safe underline offset (`up.max(font_size * 0.16).max(2.0)`).
   - Added leak-free oblique simulation tracking (`oblique_draw_faces`, cleaned in `FontCollectionData::drop`) so upright faces requested with `DWRITE_FONT_STYLE_ITALIC` or `OBLIQUE` expose `DWRITE_FONT_SIMULATIONS_OBLIQUE` (`0x0002`) and render with horizontal shear (`lm21 = scale * 0.25`) in `d2d1_com.rs`.
   - Added pure-Rust unit test (cross-platform, Windows and Linux safe): `entry429_rich_typography_effect_underline_line_height_and_oblique`.

3. **`GetWindowTextW` / `GetWindowTextLengthW` Fallback for `window_state` (`crates/al-hle/src/win64_os_ext/godot_user32_batch6.rs`)**
   - Previously `get_window_text_w` and `get_window_text_length_w` returned `0` if `window_title(h)` was missing even when `env.windows.window_state(h)` held the live control title, causing `libui-ng`'s `uiWindowsWindowTextWidth` check to fail and size `uiForm` labels (`Alignment`, `System Font`) to width `0`.
   - Added a `.filter(|st| !st.destroyed).map(|st| st.title)` fallback matching `WM_GETTEXT` / `WM_GETTEXTLENGTH` dispatch while preserving destroyed-window error semantics.

## Wave 15 Live Wayland Verification (All Visual Captures Inspected via `read_file`)

| App | Stack / Details | Result & Notes |
| --- | --- | --- |
| `sdl3_audio_01_simple_playback.exe` | Official SDL3 3.2.30 (zlib), `directsound` | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=30`, `wall=286.00ms`; opened `44100 Hz 2ch f32` `65536 B` buffer and pumped `8192 B` chunks while playing. |
| `sdl3_audio_02_simple_playback_callback.exe` | Official SDL3 3.2.30 (zlib), `directsound` callback | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=30`, `wall=192.10ms`; opened `44100 Hz 2ch f32` `65536 B` buffer and pumped `8192 B` callback chunks while playing. |
| `sdl3_audio_03_load_wav.exe` (`sample.wav`) | Official SDL3 3.2.30 (zlib), `directsound` WAV | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=30`, `wall=177.56ms`; loaded generated 440 Hz `sample.wav`, opened `44100 Hz 2ch s16` `32768 B` buffer, and pumped `4096 B` chunks while playing. |
| `libui_drawtext.exe` | Official libui-ng (MIT), Direct2D + DirectWrite | Visually verified: left `Alignment` and `System Font` labels cleanly separated beside combobox/checkbox (`88x16` instead of `0x16`); right rich text shows non-overlapping 18pt `font size`, bold `font weight`, oblique italic `font italicness`, mauve translucent `text color`, single black underline, double magenta `underline color`, and red wavy spelling error squiggle. |
| `libui_datetime.exe` | Official libui-ng (MIT), `SysDateTimePick32` | Visually verified: crisp white `2026-12-20`, `2026-12-20`, `12:00:00` date/time pickers with dropdown arrows and `Now` / `Unix epoch` buttons. |
| `d3d12_compute_indirect.exe` | Native Win64 C++ D3D12 + `d3dcompiler_47.dll` | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=2`, `800x600`, `presented=12`, `non_black_px=480000`, `wall=336.38ms`, `sha256=b2ff96a2a7e8cf6d`; compute shader updates 256 particles in `RWStructuredBuffer` and writes `D3D12_DRAW_ARGUMENTS` (`6, 256, 0, 0`) to a default-heap `RWByteAddressBuffer` (never CPU-mapped), followed by UAV-to-SRV and UAV-to-`INDIRECT_ARGUMENT` barriers and `ExecuteIndirect` rendering glowing rainbow spiral galaxy quads. |

Note: `libui-ng` on Windows leaves text background highlighting commented out (`// TODO`) in `windows/drawtext.cpp`, so every attribute implemented by `libui-ng` on Windows renders cleanly.

## Regression Re-Verification (12 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (byte-identical to Wave 14) | `3.3M`, `148123d9cbaded43` |
| `libui_controlgallery.exe` | PASS (visually verified: tab bar, controls, `Entries` group box, crisp label spacing) | `968K`, `0de07ac80d2d3728` |
| `libui_histogram.exe` | PASS (visually verified: all 10 spinboxes expanded beside live Direct2D chart) | `968K`, `01e9e11db6898ed1` |
| `nuklear_gdi.exe` | PASS (byte-identical to Wave 12-14) | `1.4M`, `132e864593a426a1` |
| `Notepad4.exe` | PASS (byte-identical to Wave 5-14) | `3.4M`, `b94c2cbe1416bb64` |
| `SciTE.exe` | PASS (byte-identical to Wave 14) | `1.4M`, `2e126e34e0fabc1f` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-14) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` (`--max-frames 3`) | PASS (`rc=0`, byte-identical to Wave 6-14) | `2ea67b924fdcb4f4` |
| `d3d12_shadowmap.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 14) | `10001f8b96cc30c9` |
| `d3d12_multi_tex_mrt.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 14) | `e9f03c9d3b448a58` |
| `raygui_controls_test_suite.exe` | PASS (`WGL` capture) | `1.6M`, `bb75c17e18a3e420` |
| `cgltf-sapp_d3d11.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 11-14) | `d8bb094226fd15c0` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`834` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `81G` used, `875G` available (`9%` used; `w15` cache trimmed to `19M`)
