# Entry 0512: M12+M13 Wave 41 (D3D11 Indirect Draw/Dispatch Fix, floooh/dcimgui Sokol Samples, Official SDL3 3.4.22 + Dear ImGui, and 23 New Raylib 5.5 Binaries)

Date: 2026-12-21
Branch: `entry512-m12-m13-wave41-cimgui-sokol-win32-sdl-raylib` (base `0b3f09e`)

## Summary

Wave 41 built official MIT-licensed `floooh/dcimgui` (`ImGui 1.93.0` + C bindings) and verified 19 official upstream Sokol `cimgui`/`imgui` C and C++ samples across both D3D11 and GLCore33 (`38` EXEs, `36/38` exiting cleanly with `rc=0`, `hle_errors=0`, `live_com_leaked=0`), caught and fixed a major D3D11 indirect draw/dispatch gap in `crates/al-hle/src/d3d11_com.rs`, ran official unmodified `SDL3.dll` 3.4.22 across D3D11 (`SDL_Renderer`), D3D12 (`SDL_GPU`), and OpenGL 3.x plus Dear ImGui 1.91.9 `example_win32_opengl3.exe`, verified 22/23 new unmodified Raylib 5.5 C examples, and confirmed 10/10 standard desktop and audio regressions bit-for-bit in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- **Real D3D11 bug found and fixed (`crates/al-hle/src/d3d11_com.rs`)**:
  - Visual side-by-side comparison of official Sokol `draw-indirect-sapp` showed `draw-indirect-sapp_gl.png` rendering all **524,288 GPU-culled rainbow gyroid cubes** (`250,567` non-black pixels), while `draw-indirect-sapp_d3d11.png` rendered **zero cubes** (`47,648` non-black pixels, UI overlay only).
  - Root cause: `ID3D11DeviceContext` vtable slots `39` (`DrawIndexedInstancedIndirect`), `40` (`DrawInstancedIndirect`), and `42` (`DispatchIndirect`) in `VTBL_DEVICE_CONTEXT1` were unwired `s_vd()` no-ops, even though `al-rhi` already supports `D3d12ExecCommand::DrawIndexedIndirect`, `DrawIndirect`, and `DispatchIndirect` along with their `COMPUTE_SHADER -> DRAW_INDIRECT` barriers.
  - Fix: Implemented `ctx_draw_indexed_instanced_indirect_impl`, `ctx_draw_instanced_indirect_impl`, and `ctx_dispatch_indirect_impl` (sharing `ensure_gfx_pso_and_emit_draw_with_extra_res` and `emit_compute_dispatch`, validating `D3d11Payload::Buffer` ownership via `Arc::ptr_eq`, and recording `arg_buf_id` in `pending.referenced_res_ids`), and wired vtable slots `39`, `40`, and `42`.
  - After rebuild, `draw-indirect-sapp_d3d11.exe` rendered all **524,288 rainbow gyroid cubes** cleanly (`non_black_px=267,305`, `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1203.92ms`, `sha256=2c78a8bd59c21e17`), visually matching GLCore33.
- **Official unmodified `SDL3.dll` 3.4.22 (zlib) + Dear ImGui 1.91.9 (MIT)** passed across all three rendering backends on the first try:
  - `example_win32_opengl3.exe` (Win32 + WGL): `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=870.95ms`, `sha256=db5359452e7f3bb9`.
  - `example_sdl3_sdlrenderer3.exe` (`SDL3.dll` auto-selecting D3D11 + DXGI): `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=602.40ms`, `sha256=c66f4aab1f960c92`.
  - `example_sdl3_opengl3.exe` (`SDL3.dll` + WGL): `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=892.81ms`, `sha256=aa5d654c66ac39a1`.
  - `example_sdl3_sdlgpu3.exe` (`SDL3.dll` `SDL_GPU` on D3D12): `rc=0`, `hle_errors=0`, `live_com_leaked=6`, `wall=574.35ms`, `sha256=bc169a4e4bc81516`.
- **19 official upstream Sokol `cimgui`/`imgui` samples** (`38` EXEs across D3D11 and GLCore33) built cleanly from `floooh/dcimgui` (`ImGui 1.93.0`) + `floooh/sokol-samples`: `18/19` pairs (`36/38` EXEs) exited cleanly with `rc=0`, `hle_errors=0`, `live_com_leaked=0`, and matched visually between D3D11 and GLCore33 (with D3D11 additionally supporting `SG_PIXELFORMAT_R8SN` render/blend/MSAA in `pixelformats-sapp`, where GLCore33 showed the red X unsupported tile).
- **23 new unmodified official Raylib 5.5 C examples** (`4 audio_*`, `1 shaders_*`, `5 text_*`, `10 textures_*`, `3 core_*`) built on the first try; `22/23` exited with `rc=0`, `hle_errors=0`, `live_com_leaked=0`, and passed visual inspection via `read_file`.
- **10/10 standard desktop and audio regressions** matched Waves 37, 38, 39, and 40 bit-for-bit after the `d3d11_com.rs` change.
- Kept all Wave 41 sources, `dcimgui`, `SDL3-devel-3.4.22-mingw`, compiled binaries, and PNG captures strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w41` (`777M`).

## Real Bug Found and Fixed

1. **Missing `ID3D11DeviceContext` indirect draw and dispatch slots (`crates/al-hle/src/d3d11_com.rs`)**
   - Symptom: `draw-indirect-sapp_d3d11.exe` drew only the Dear ImGui UI (`non_black_px=47,648`), while `draw-indirect-sapp_gl.exe` rendered 524,288 GPU-culled rainbow cubes (`non_black_px=250,567`).
   - Root cause: `VTBL_DEVICE_CONTEXT1` left slots `39` (`DrawIndexedInstancedIndirect`), `40` (`DrawInstancedIndirect`), and `42` (`DispatchIndirect`) wired to the no-op `s_vd()` stub.
   - Fix:
     - Added `ensure_gfx_pso_and_emit_draw_with_extra_res` (delegated by `ensure_gfx_pso_and_emit_draw`) to register `arg_buf_id` in `pending.referenced_res_ids`.
     - Extracted `emit_compute_dispatch` shared by `ctx_dispatch_impl` and `ctx_dispatch_indirect_impl`.
     - Added `indirect_arg_buffer_id` checking `D3d11Payload::Buffer` validity and device `Arc::ptr_eq`.
     - Implemented `ctx_draw_indexed_instanced_indirect_impl` (`stride=20`, `max_count=1`), `ctx_draw_instanced_indirect_impl` (`stride=16`, `max_count=1`), and `ctx_dispatch_indirect_impl`, adding ABI wrappers `cx_dr_ii_ind`, `cx_dr_i_ind`, and `cx_disp_ind` at slots `39`, `40`, and `42`.
   - Verified: Re-running `draw-indirect-sapp_d3d11.exe` produced `non_black_px=267,305` (`sha256=2c78a8bd59c21e17`), visually matching `draw-indirect-sapp_gl.png`.

## Unit Tests Added (Headless-CI Safe)

- `crates/al-hle/src/d3d11_com.rs`: `entry512_d3d11_indirect_draw_and_dispatch_emit_commands` (uses `make_synthetic_d3d11_device_and_ctx` with zero live Vulkan GPU requirement; asserts `VTBL_DEVICE_CONTEXT1` slots `39`, `40`, and `42` are non-stub, invokes them via `extern "win64"`, verifies null argument buffers emit zero commands, and checks exact `DrawIndexedIndirect`, `DrawIndirect`, and `DispatchIndirect` payloads and `referenced_res_ids` membership).

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs` (`+326/-9`)
- `docs/devlog/entries/0512_m12_m13_wave41_cimgui_sokol_win32_sdl_raylib.md`

`crates/al-hle/src/d3d12_com.rs`, `crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 41 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

### Official Dear ImGui 1.91.9 & Unmodified `SDL3.dll` 3.4.22

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `example_win32_opengl3.exe` | Win32 + OpenGL 3.x WGL (`1280x800`) | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=870.95ms`, `sha256=db5359452e7f3bb9`. Crisp Dear ImGui `1.91.9 (19190)`. |
| `example_sdl3_sdlrenderer3.exe` | `SDL3.dll` 3.4.22 auto-selecting D3D11 (`1280x720`) | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=602.40ms`, `sha256=c66f4aab1f960c92`. Crisp Dear ImGui (`hle_calls=21,782`, `d3d11.dll=1`, `dxgi.dll=4`). |
| `example_sdl3_opengl3.exe` | `SDL3.dll` 3.4.22 + WGL (`1280x720`) | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=892.81ms`, `sha256=aa5d654c66ac39a1`. Crisp Dear ImGui (`hle_calls=20,602`, `opengl32.dll=82`). |
| `example_sdl3_sdlgpu3.exe` | `SDL3.dll` 3.4.22 `SDL_GPU` on D3D12 (`1280x720`) | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=6`, `wall=574.35ms`, `sha256=bc169a4e4bc81516`. Crisp Dear ImGui (`d3d12.dll=9`, `dxgi.dll=5`, `alsc_hits=12`, `pso_compiled=1`). |
| `example_win32_directx10.exe` | Win32 + D3D10 | Unresolved import `d3d10.dll!D3D10CreateDeviceAndSwapChain` (out of scope for this wave). |

### Official Sokol `cimgui`/`imgui` Samples (`floooh/dcimgui`, D3D11 vs GLCore33)

| Sample | D3D11 (`sha256` / status) | GLCore33 (`sha256` / status) | Side-by-Side Visual Check |
| --- | --- | --- | --- |
| `cimgui-sapp` | `b3e2becf93f1efde` (`rc=0`, `472.49ms`) | `d961b6e59be12be1` (`rc=0`, `633.37ms`) | Identical `Debug` + `Dear ImGui Demo (1.93.0)` on amber clear |
| `imgui-sapp` | `30c59d9d99348dd3` (`rc=0`, `532.43ms`) | `1474f0e2d2c9a1c9` (`rc=0`, `660.91ms`) | Identical `Debug` + `Dear ImGui Demo (1.93.0)` on blue clear |
| `imgui-usercallback-sapp` | `4fcaee4e087a2269` (`rc=0`, `352.39ms`) | `3cb73c7ae765327d` (`rc=0`, `368.43ms`) | Both custom `sokol-gfx` & `sokol-gl` 3D cube callbacks crisp |
| `imgui-images-sapp` | `7c41ee9baacd2549` (`rc=0`, `316.01ms`) | `0befc194954bfcf3` (`rc=0`, `346.89ms`) | Identical nearest/linear & repeat UV wrap test quads |
| `imgui-perf-sapp` | `24bcb7330ef024e3` (`rc=0`, `316.70ms`) | `c96fd82dbba01375` (`rc=0`, `391.30ms`) | Identical 16 overlapping ImGui windows & frame timings |
| `customresolve-sapp` | `abab557a3e5056bc` (`rc=0`, `346.65ms`) | `d50e7c9987af58f1` (`rc=0`, `426.79ms`) | Identical 4x MSAA custom sample-weight resolve triangle |
| `letterbox-sapp` | `55c97e39ad96d298` (`rc=0`, `335.39ms`) | `5460625789dc62b2` (`rc=0`, `394.43ms`) | Identical gradient, corner markers, and letterbox controls |
| `writeimage-sapp` | `351a62bba7322cd6` (`rc=0`, `459.83ms`) | `3146e697b4f3e549` (`rc=0`, `578.91ms`) | Identical concentric blue/green square texture & controls |
| `dyntex3d-sapp` | `c59d8ecac173c0cd` (`rc=0`, `362.22ms`) | `ddf05cdefede26c8` (`rc=0`, `424.54ms`) | Identical 3D dynamic RGB nested square texture |
| `imageblur-sapp` | `7fc392ea9936d5d2` (`rc=0`, `1090.37ms`) | `d1ad4a335bc8b95b` (`rc=0`, `640.71ms`) | Identical blurred `baboon.png` (`Filter Size=1`, `Iterations=2`) |
| `blend-playground-sapp` | `3ee49d0dfa5501e5` (`rc=0`, `rc=0`) | `b6db141419412acf` (`rc=0`, `rc=0`) | Identical translucent QOI dice (`All ok.`) over checkerboard |
| `pixelformats-sapp` | `e28b13786bd43052` (`rc=0`, `1490.39ms`) | `8c70e189f85937f1` (`rc=0`, `1108.45ms`) | D3D11 renders `R8`, `R8SN`, `R16`, `R16SN`, `R16F`; GL marks `R8SN` RT unsupported |
| `drawcallperf-sapp` | `eb3c75db19721348` (`rc=0`, `848.13ms`) | `b21c10380eab1f56` (`rc=0`, `660.70ms`) | Identical 100 instanced red cubes ring & uniform stats |
| `events-sapp` | `653984b92e23becb` (`rc=0`, `300.42ms`) | `19cdd1a492ae21c3` (`rc=0`, `385.60ms`) | Identical event inspector grid |
| `cursor-sapp` | `5f545dcc2ba4be02` (`rc=0`) | `056ae97e7a88a056` (`rc=0`, `381.58ms`) | Identical system & custom cursor button panel |
| `ilbm-sapp` | `f9f8999cbdda129a` (`rc=0`, `473.72ms`) | `c5720abdf7328b96` (`rc=0`, `388.43ms`) | Identical 1985 Amiga `celtic_woman.iff` (320x200, 256 colors) |
| `filedialog-sapp` | `17ec904cfaf35115` (`rc=0`, `297.30ms`) | `7d188311e62f2ff3` (`rc=0`, `354.57ms`) | Identical `Save As...`/`Save`/`Load...` editor UI |
| `draw-indirect-sapp` | `2c78a8bd59c21e17` (`rc=0`, `1203.92ms`, fixed) | `1f0976d29c32aa4b` (`rc=0`, `1097.69ms`) | Fixed from `47,648` to `267,305` non-black px; matches GL (`250,567` px) |
| `imgui-highdpi-sapp` | `rc=124` (expected quit-cancel) | `ed21033d226ccbec` (`rc=124`, `1920x1080`) | Sample calls `sapp_cancel_quit()` on `WM_CLOSE` to open `"Really Quit?"` modal; `gdb` confirmed D3D11 actively presents inside `dxgi_swapchain_present_impl`. |

Note: `shdfeatures-sapp` requires external `ozz-animation` (`ozzutil`), and `droptest-sapp` requires linking `sokol_fetch.obj` (not passed in the Wave 41 extra script).

### 23 New Unmodified Raylib 5.5 C Binaries (22/23 `rc=0`, `hle_errors=0`, `live_com_leaked=0`)

| App | Wall | Capture SHA-256 (16) | Visual Check |
| --- | --- | --- | --- |
| `audio_mixed_processor.exe` | `5237.39ms` | `e583b0ca79be14b9` | Crisp distortion exponent slider & prompt |
| `audio_music_stream.exe` | `5279.29ms` | `fa30bfb23f878c13` | Crisp music progress bar & controls |
| `audio_sound_multi.exe` | `5286.42ms` | `4b8021b7a1c106a9` | Clean multi-voice WAV trigger prompt |
| `audio_stream_effects.exe` | `5261.05ms` | `0f34601b71707021` | Crisp LPF/Delay toggle prompt & progress bar |
| `core_custom_frame_control.exe` | `rc=124` | `2929e4aab945c2d4` | Captured red circle & grid; upstream `1.0f/0.0f` shows `-2147483648` FPS on frame 1; paces in `hle_sleep(14)` (`WaitTime`) without `SUPPORT_CUSTOM_FRAME_CONTROL` |
| `core_smooth_pixelperfect.exe` | `371.97ms` | `05a301a5d906cba1` | Crisp `160x90` pixel-perfect rotated shapes on `800x450` |
| `core_window_flags.exe` | `351.39ms` | `2d7e3629624ef05e` | Crisp window flag checklist & red circle, `1542 FPS` |
| `shaders_hot_reloading.exe` | `387.21ms` | `57512224a4c4547e` | Blue shader canvas with corner red dot & timestamp |
| `text_font_filters.exe` | `414.75ms` | `da953cd6892946ae` | Crisp Gothic TTF font (`POINT` filter) at 96px |
| `text_format_text.exe` | `349.49ms` | `2faa5fa36b6618c4` | Crisp multi-color formatted score & elapsed time |
| `text_input_box.exe` | `342.06ms` | `e7869a440fd5ad33` | Clean input box & character counter `0/9` |
| `text_rectangle_bounds.exe` | `346.56ms` | `fbab21229d2ed9f2` | Crisp clipped word-wrapped container & resize handle |
| `text_writing_anim.exe` | `342.21ms` | `881196957126ac18` | Clean typewriter prompt screen (frame 3) |
| `textures_background_scrolling.exe` | `362.29ms` | `a0408523704ea394` | Crisp layered parallax street scene |
| `textures_bunnymark.exe` | `351.24ms` | `bf41c97aab55ac4e` | Clean top banner (`1177 FPS`, `bunnies: 0`) |
| `textures_image_loading.exe` | `350.86ms` | `067f11efd3c4c693` | Crisp Raylib square logo loaded via image path |
| `textures_image_text.exe` | `393.99ms` | `cd5bef3b23f9943b` | Crisp parrots photo with red & white Gothic text |
| `textures_logo_raylib.exe` | `344.68ms` | `794ed855061f5a93` | Crisp geometric Raylib square texture |
| `textures_sprite_anim.exe` | `351.90ms` | `550b5ad21c2c0b05` | Crisp Scarfy sprite sheet, highlight box, speed bar |
| `textures_sprite_button.exe` | `373.06ms` | `33c9f3814602dfc0` | Crisp centered `SHARE` sprite button |
| `textures_sprite_explosion.exe` | `410.65ms` | `6ee3009fa96aa831` | Blank RAYWHITE canvas until click triggers explosion |
| `textures_srcrec_dstrec.exe` | `361.03ms` | `802adf29aadd38b0` | Crisp scaled Scarfy sprite with crosshair guides |
| `textures_to_image.exe` | `347.09ms` | `067f11efd3c4c693` | Crisp Raylib square round-tripped via image conversion |

## Regression Re-Verification (Post-Fix, 10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37/38/39/40). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37/38/39/40). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=471.85ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37/38/39/40). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37/38/39/40). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=424.80ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37/38/39/40). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=547.19ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37/38/39/40). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=247.11ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37/38/39/40). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=456.50ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37/38/39/40). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=362.64ms`, `sha256=3899d69b8d5e1337` (MATCH vs Waves 37/38/39/40). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=333.57ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1017` passed, `0` failed, `1` ignored)
- Wave 41 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w41`): `777M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.9G` free)
