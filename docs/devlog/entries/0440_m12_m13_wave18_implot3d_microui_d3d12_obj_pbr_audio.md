# Entry 0440: M12+M13 Wave 18 (Official ImPlot3D, MicroUI, Native D3D12 PBR OBJ Viewer, and Real WAV/FLAC/MP3/OGG Audio Decoders)

Date: 2026-12-20
Branch: `entry440-m12-m13-wave18-implot3d-microui-d3d12-obj-pbr-audio-decoders` (base `79670e8`)

## Summary

Wave 18 expands M12 and M13 verification on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg) with 6 new Win64 PE64 binaries built with `zig` (`x86_64-windows-gnu`) from official permissive open-source C/C++ libraries: **ImPlot3D v0.6** (DX11, DX12, and OpenGL 3), **MicroUI** (unmodified `rxi/microui` + SDL2 2.32.2 + OpenGL 1.1), a native **D3D12 Cook-Torrance PBR OBJ viewer** powered by **tinyobjloader** (`tiny_obj_c.c` + `tobj_tess.c`), and an in-process **WAV/FLAC/MP3/OGG decoder pipeline** (`dr_wav.h`, `dr_flac.h`, `dr_mp3.h`, `stb_vorbis.c`) streaming decoded PCM into XAudio2, WASAPI, and DirectSound.

While verifying `audio_decoders_probe.exe`, we caught and fixed a real headless XAudio2 deadlock in `crates/al-hle/src/xaudio2_com/live.rs`: when no live OS audio reader drains `CaptureAudioSink` (4,096 frames), `LivePump::run` spun forever on `Ok(0)` and froze `SamplesPlayed` at `4,320` (9 quanta). Fixing the headless full-ring branch and switching headless pacing to deadline-based 10 ms ticks allowed all `9,600/9,600` decoded FLAC frames to retire cleanly at real-time pace (`exit_code=0`, `bend=1`, `send=1`, `refs_left=0`).

Only `crates/al-hle/src/xaudio2_com/live.rs` and this devlog were edited. `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, `Cargo.lock`, and PRs #89-#90 conflict files (`winhttp_ext.rs`, `tls13.rs`, `websocket.rs`, `gui_apps_batch15.rs`, `symbol_table.rs`) were left untouched.

## Changes Landed

1. **Headless XAudio2 `LivePump` Full-Ring Fix & Deadline Pacing (`crates/al-hle/src/xaudio2_com/live.rs`)**
   - Stopped `LivePump::run` from spinning indefinitely on `Ok(0)` when writing to an undrained headless `CaptureAudioSink` (`if headless => break`). Live OS sinks (ALSA/WASAPI) still wait 2 ms on back-pressure.
   - Replaced fixed post-work `sleep(10ms)` on headless sinks with deadline-based `next_tick += 10ms` pacing and a 100 ms stall resync clamp so guest audio buffers retire smoothly at 1.0x real-time without drift.
   - Added cross-platform unit test `headless_pump_advances_past_full_capture_ring` using a 960-frame (2-quantum) capture ring and a 4,800-frame (10-quantum) stereo buffer verified directly through XAudio2 COM vtables.

## Wave 18 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Visual Notes |
| --- | --- | --- |
| `implot3d_dx11.exe` | Official `brenocq/implot3d` v0.6 (MIT) + Dear ImGui v1.91.9, DX11 (`1280x760`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=10`, `non_black_px=972800`, `wall=353.55ms`, `sha256=1b1b978a6625b665`. Visually verified 4 panels: Viridis 3D ripple surface, 3D helix + scatter markers, emerald 3D torus mesh wireframe, and golden trefoil knot with crisp axes and legends. |
| `implot3d_dx12.exe` | Official `brenocq/implot3d` v0.6 (MIT) + Dear ImGui v1.91.9, DX12 (`1280x760`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=2`, `presented=10`, `non_black_px=972800`, `wall=195.89ms`, `sha256=951380d43b102c82`. Matches DX11/GL3 across all 4 plots, axes, labels, and legends. |
| `implot3d_gl3.exe` | Official `brenocq/implot3d` v0.6 (MIT) + Dear ImGui v1.91.9, WGL GL3 (`1280x760`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `non_black_px=972800`, `wall=288.48ms`, `sha256=df517f1a29f875ef`. Matches DX11/DX12 cleanly. |
| `microui_demo.exe` | Unmodified `rxi/microui` (MIT) + `demo/main.c` + `demo/renderer.c` + SDL2 2.32.2 + OpenGL 1.1 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `OPENGL32.dll=364`, `non_black_px=480000`, `wall=275.38ms`, `sha256=63c8374351994341`. Visually verified Demo Window (collapsible headers, buttons, tree nodes, RGB sliders, `#5A5F64` swatch), Log Window (panel + textbox + Submit), Style Editor RGBA sliders, icons, scissor clipping, and crisp `GL_ALPHA` bitmap font atlas. |
| `d3d12_obj_pbr.exe` | Official `tinyobjloader` C11 (`tiny_obj_c.c` + `tobj_tess.c`, MIT) + D3D12 Cook-Torrance GGX PBR + `D32_FLOAT` depth (`960x720`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=2`, `pso_compiled=1`, `presented=10`, `non_black_px=691200`, `wall=148.07ms`, `sha256=e353467cc4bb8caa`. Loaded `hero_sculpture.obj` + `.mtl` (`4` shapes, `4` PBR materials, `5525` unique verts, `10200` tris). Visually verified brushed gold torus knot, sapphire inner sphere with crisp depth occlusion, tilted copper ring, and solid matte slate pedestal after fixing the test OBJ pedestal side winding order. |
| `audio_decoders_probe.exe` | Official `dr_wav.h`, `dr_flac.h`, `dr_mp3.h` (MIT-0/Unlicense), `stb_vorbis.c` -> XAudio2 (`xaudio2_9.dll`), WASAPI, DirectSound | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=278.17ms`. All 4 decoders returned exact `28800` frames at `48000 Hz` stereo (`wav`/`flac` peak `0.0936`, `mp3` `0.0890`, `ogg` `0.0945`, `wav_eq_flac=1`). XAudio2 retired `9600/9600` decoded FLAC frames (`queued=0`, `bstart=1`, `bend=1`, `send=1`, `refs_left=0`). WASAPI wrote `4800` decoded MP3 frames (`mix_sr=48000`, `mix_ch=2`, `mix_bits=32`). DirectSound locked and streamed `115200` decoded OGG bytes (`status=0x1`, `refs_left=0`). |

## Regression Re-Verification (11 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `nanovg_demo.exe` (`--max-frames 12`) | PASS (visually verified via `read_file`) | `1800803B`, `44dd04b04381fce0` |
| `codeedit_dx12.exe` (`--max-frames 10`) | PASS (byte-identical to Wave 17 devlog) | `64851B`, `92721ba61c4a2484` |
| `d3d12_cubemap_reflect.exe` (`--max-frames 8`) | PASS (visually verified via `read_file`) | `380388B`, `df846fe50dba5233` |
| `d3d12_hdr_bloom.exe` (`--max-frames 8`) | PASS (visually verified via `read_file`) | `224835B`, `e6f7e320dade4ac1` |
| `mf_video_window.exe` (`test_video.y4m`, `--max-frames 12`) | PASS (visually verified via `read_file`) | `24047B`, `5dd78978ede4319c` |
| `libui_drawtext.exe` | PASS (byte-identical to Wave 16-17) | `989033B`, `902bce8fc9b2d50e` |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (byte-identical to Wave 14-17) | `3373583B`, `148123d9cbaded43` |
| `nuklear_gdi.exe` | PASS (byte-identical to Wave 12-17) | `1440773B`, `132e864593a426a1` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-17) | `2971723B`, `af8b7128194eb0fc` |
| `CactusViewer.exe` (`--max-frames 3`) | PASS (`rc=0`, visually verified via `read_file`) | `47080B`, `663ba0ddcb921fc5` |
| `cgltf-sapp_d3d11.exe` (`--max-frames 6`) | PASS (`rc=0`, byte-identical to Wave 11-17) | `19496B`, `d8bb094226fd15c0` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`846` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `82G` used before, `82G` used after (`874G` available, `9%` used; `w18` cache is `89M`)
