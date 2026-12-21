# Entry 0477: M12+M13 Wave 30 (Live Real `fxc.exe` D3D11 HS5/DS5/GS5 Tessellation, DirectWrite Per-Range Drawing Effects, SDL3 Audio+Compute, and Official Raylib 5.5 / Sokol Samples)

Date: 2026-12-21
Branch: `entry477-m12-m13-wave30-d3d11-fxc-tess-directwrite-sdl3-apps` (base `feb7e26`)

## Summary

Wave 30 completes five milestones strictly on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg) with zero external crates:

1. **Live Real `fxc.exe` D3D11 `vs_5_0 -> hs_5_0 -> ds_5_0 -> gs_5_0 -> ps_5_0` Tessellation + 4x MSAA (`d3d11_tess_gs_msaa_live.exe`):** Compiled 12 unmodified SM 5.0 shaders with Windows SDK `fxc.exe` (`10.0.22000.0`) and built a native Win64 C++ app (Zig 0.15.2) exercising Entry #473's real `hs_5_0`/`ds_5_0` lowering end-to-end with zero fallback geometry. Renders BOTH a wavy dome tessellated from a **single 4-control-point quad patch** (`tessFactor=14`, full 5-stage pipeline feeding `gs_main` barycentric wireframe + `gs_crest` `[maxvertexcount(6)]` amplification) AND a **single 3-control-point triangle patch** with **distinct edge/inside tessellation factors** (`edges=11,6,4`, `inside=9`), resolved from 4x MSAA color + `D24_UNORM_S8_UINT` depth (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=5`, `presented=6`, `non_black_px=518400`, `wall=385.19ms`). Also re-ran Wave 28's `d3d11_tess_gs_msaa.exe` (identical SHA `f66aa88076520d3b`) and `d3d11_iso_tess.exe` (noted real follow-up gap below).
2. **DirectWrite + Direct2D Per-Range `SetDrawingEffect` Brush Fix (`crates/al-hle/src/dwrite_com.rs`, `crates/al-hle/src/d2d1_com.rs`):** While visually auditing `dwrite_layout_studio.png`, Card 1 showed bold, italic, underline, strikethrough, and Georgia serif font overrides properly, yet all styled ranges rendered in the default ink brush because `extract_layout_from_state` did not forward `effective_drawing_effect_at` and `composite_extracted_glyph_runs` ignored per-run/per-decoration brush overrides. Added `drawing_effect: Option<usize>` to `ExtractedGlyphRun` and `ExtractedTextDecoration`, split runs and decoration spans whenever the active drawing effect changes, and resolved per-range brushes (with a small pointer cache and safe fallback to the default brush) inside `composite_extracted_glyph_runs`. Re-running `dwrite_layout_studio.exe` lit up coral bold, teal italic, cobalt underline, muted strikethrough, and plum 22px Georgia serif cleanly (`passes=18 fails=0`, `families=7`, `lines=3`, `clusters=95`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`). Added unit test `entry477_draw_text_layout_per_range_drawing_effect_colors`.
3. **Native Win64 SDL3 Audio Stream + Controller Probe + SDL_GPU D3D12 Compute-to-Graphics App (`sdl3_audio_compute_app.exe`):** Linked cached static SDL3 (`libSDL3.a` from `w13/build_sdl3/`) into a native Win64 C app exercising `SDL_Init` (video, audio, joystick, controller subsystems), joystick and controller enumeration APIs, `SDL_AudioStream` stereo F32 multi-voice chord synthesis/mixing (`audio_dev=1`, `audio_bytes=76800`, `rms=0.2354`), and an `SDL_GPU` D3D12 compute shader (`cs_5_1`) updating 1,024 swirling particles in an `RWStructuredBuffer` read directly by the vertex shader (`vs_5_1`, `StructuredBuffer`) over pulsing audio-reactive concentric rings (`exit_code=0`, `hle_errors=0`, `alsc_hits=10`, `pso_compiled=3`, `presented=12`, `non_black_px=518400`, `wall=449.62ms`).
4. **8 Brand-New Unmodified Official Upstream Samples (12 executables):** Built and visually inspected EVERY PNG for 4 new unmodified Raylib 5.5 examples (`shaders_vertex_displacement`, `shaders_texture_waves`, `models_billboard`, `textures_blend_modes`) plus 4 new unmodified Sokol samples from `floooh/sokol-samples` (`write-storageimage-sapp`, `sbuftex-sapp`, `compositemode-sapp`, `mrt-pixelformats-sapp`, each compiled for both D3D11 and GLCore33 via `sokol-shdc.exe` inside `al-run --no-gpu`). All 12 executables passed with `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, and matching D3D11 vs GLCore33 visuals.
5. **10/10 Standard Regression Re-Verification:** Re-ran all 10 prior Wayland and audio regression apps (`7zFM.exe`, `Notepad3.exe`, `CactusViewer.exe`, `sqlite3_win32_browser.exe`, `comctl32_inspector.exe`, `d3d12_imgui_workstation.exe`, `d3d12_mesh_shader_scene.exe`, `d3d12_dxr_pipeline_scene.exe`, `zig_mt_workstation.exe`, `audio_decoders_probe.exe`) with 10/10 passing and identical deterministic SHA256 hashes.

## Follow-Up Gap Found (Out of Scope for Entry 0477)

- **Wave 28 `d3d11_iso_tess.exe` (`w28/bin/d3d11_iso_tess.exe`):** Re-running this older isolated test still returns `vkCreateGraphicsPipelines failed (res=-13, pso=14, rts=[37], ds=0, cull=1, inputs=[("POSITION", 0, 0)], attrs=1, binds=1)` (`hle_errors=3`, `pso_compiled=0`, `non_black_px=0`). Its `hs_t.h` declares split `o0.xyz` + `o0.w` control-point outputs while `ds_t.h` reads only `vicp[4][0].xy` with no geometry shader, whereas the fresh `d3d11_tess_gs_msaa_live.exe` (both quad uniform and triangle distinct factors) compiles all 5 PSOs and renders cleanly on Lavapipe. `crates/al-shader` and `crates/al-rhi` are outside Entry 0477 scope.
- **`sdl3_audio_compute_app.exe` `live_com_leaked=8`:** Clean exit (`rc=0`, `hle_errors=0`), with 8 internal SDL3 D3D12 COM references held past `SDL_Quit` (similar to prior SDL3/CactusViewer runs).

## Scope & Files Changed

- `crates/al-hle/src/dwrite_com.rs`
- `crates/al-hle/src/d2d1_com.rs`
- `docs/devlog/entries/0477_m12_m13_wave30_d3d11_fxc_tess_directwrite_sdl3_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, `crates/al-runtime`, and `xtask` were left untouched. Zero external crates added.

## Wave 30 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d11_tess_gs_msaa_live.exe` | Win64 C++ D3D11 (`fxc.exe` SM 5.0, quad 4-CP + tri 3-CP distinct + GS5 + 4x MSAA, `960x540`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=5`, `presented=6`, `wall=385.19ms`, `non_black_px=518400`, `sha256=96611aba82f187e8`. Visually confirmed wavy teal/gold dome with GS wireframe + crest spikes (single 4-CP quad patch, factor 14) and asymmetric coral/gold triangle patch (distinct edges 11, 6, 4 / inside 9). |
| `d3d11_tess_gs_msaa.exe` (w28) | Win64 C++ D3D11 (re-run, `960x540`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=4`, `presented=10`, `wall=304.33ms`, `non_black_px=518400`, `sha256=f66aa88076520d3b` (identical to Wave 28). |
| `d3d11_iso_tess.exe` (w28) | Win64 C++ D3D11 (re-run, `640x480`) | `rc=0`, `hle_errors=3`, `pso_compiled=0`, `non_black_px=0`, `sha256=92219453ddf102b9`. Documented `vkCreateGraphicsPipelines res=-13` gap on split `o0.xyz`/`o0.w` HS/DS pair. |
| `dwrite_layout_studio.exe` | Win64 C++ DirectWrite + Direct2D (`1040x680`) | `rc=0`, `passes=18 fails=0`, `families=7`, `lines=3`, `clusters=95`, `hle_errors=0`, `live_com_leaked=0`, `wall=332.02ms`, `non_black_px=707200`, `sha256=7ab1d60c23404720` (pre-fix: `99a3d8d72e579cc8`). Visually confirmed per-range coral bold, teal italic, cobalt underline, muted strikethrough, plum Georgia serif, bounding box, min-width rule, all 4 alignments, red caret, and teal hit-test range highlight. |
| `sdl3_audio_compute_app.exe` | Win64 C SDL3 3.2.30 (`SDL_GPU` D3D12 `cs_5_1` + `vs_5_1` + `SDL_AudioStream`, `960x540`) | `rc=0`, `SDL3_GPU driver=direct3d12`, `audio_dev=1 audio_bytes=76800 rms=0.2354`, `hle_errors=0`, `alsc_hits=10`, `pso_compiled=3`, `presented=12`, `wall=449.62ms`, `non_black_px=518400`, `sha256=ba69a8e6c04e30e4`. Visually confirmed 1,024 luminous swirling spiral particles from compute storage buffer over audio-reactive concentric rings. |
| `shaders_vertex_displacement.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=711.96ms`, `non_black_px=360000`, `sha256=b2e77c6c031aae4b`. Visually confirmed displaced 3D Perlin terrain mesh and crisp `71 FPS` text. |
| `shaders_texture_waves.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=588.54ms`, `non_black_px=360000`, `sha256=dd0e33d5d9f5c6f6`. Visually confirmed sparkling deep-indigo wave-warped starfield. |
| `models_billboard.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=577.57ms`, `non_black_px=359992`, `sha256=3410ae27c6e575ca`. Visually confirmed dual 3D billboard scarecrows over perspective grid and `95 FPS`. |
| `textures_blend_modes.exe` | Unmodified Raylib 5.5 (GLCore33, `800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=577.51ms`, `non_black_px=360000`, `sha256=5d446910e86278a9`. Visually confirmed layered cyberpunk street skyline with `BLEND_ALPHA` and crisp labels. |
| `write-storageimage-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=31`, `wall=607.79ms`, `non_black_px=262143`, `sha256=fa1ed1e61624c710`. Visually confirmed compute-written wrap-scrolling RG storage image. |
| `write-storageimage-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=603.24ms`, `non_black_px=262143`, `sha256=81e354747e6f8d9e`. Matches D3D11 capture. |
| `sbuftex-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=31`, `wall=614.09ms`, `non_black_px=480000`, `sha256=0986320d90cbfe62`. Visually confirmed storage-buffer textured checker cube. |
| `sbuftex-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=620.69ms`, `non_black_px=480000`, `sha256=8bf96329c3c4a4d7`. Matches D3D11 capture. |
| `compositemode-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=31`, `wall=624.43ms`, `non_black_px=99932`, `sha256=18b2dd2787a7c781`. Visually confirmed crisp magenta/blue/green cube. |
| `compositemode-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=597.51ms`, `non_black_px=100574`, `sha256=0f9092523682d54c`. Matches D3D11 capture. |
| `mrt-pixelformats-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=31`, `wall=661.84ms`, `non_black_px=419038`, `sha256=13cd860efcf874f4`. Visually confirmed 3 multi-format offscreen MRT views (R, RG, iridescent packed). |
| `mrt-pixelformats-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=649.96ms`, `non_black_px=419102`, `sha256=40ad375163472e84`. Matches D3D11 capture. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (identical to Waves 26-29). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (identical to Waves 26-29). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=270.75ms`, `non_black_px=560000`, `sha256=663ba0ddcb921fc5` (identical to Waves 26-29). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (identical to Waves 26-29). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=204.56ms`, `non_black_px=545214`, `sha256=afacc6e5f831f0f8` (identical to Waves 26-29). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=2`, `presented=14`, `wall=321.67ms`, `non_black_px=970830`, `sha256=9f0e7399d8a2e0ca`. Visually verified crisp 4-panel ImGui/ImPlot/ImNodes/ColorTextEdit UI (frame 13). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `alsc_hits=3`, `presented=6`, `wall=107.05ms`, `non_black_px=518400`, `sha256=0321575f716cb27f`. Visually verified crisp 3D octahedra and pillars over tiled floor. |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `wall=306.88ms`, `non_black_px=518400`, `sha256=3556f49e175bcc01` (identical to Waves 26-29). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=130.37ms`, `non_black_px=537600`, `sha256=3899d69b8d5e1337` (identical to Waves 26-29). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=252.72ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`992` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 30 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w30`): `119M`
- WSL disk usage (`df -h /`): `86G` used, `871G` available (`9%` used)
