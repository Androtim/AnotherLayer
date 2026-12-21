# Entry 0503: M12+M13 Wave 38 (D3D12 Multi-Queue Timeline Sync, D3D11 OM UAV Fix, and 28 Unmodified Nuklear/microUI/Sokol/Raylib Binaries)

Date: 2026-12-21
Branch: `entry503-m12-m13-wave38-d3d12-multiqueue-nuklear-sokol-raylib` (base `ceafb3c`)

## Summary

Wave 38 built and verified a native Win64 C++ D3D12 multi-queue timeline synchronization proof app (`d3d12_multiqueue_timeline_app.exe`); verified 28 brand-new unmodified official upstream C/C++ desktop/3D sample binaries across Sokol, Nuklear, microUI, `stb_image`, and Raylib 5.5 (22 distinct samples total); visually caught and fixed a real `al-hle` D3D11 bug where `ID3D11DeviceContext::OMSetRenderTargetsAndUnorderedAccessViews` (vtable slot 34) was unimplemented and pixel-shader UAV bindings were never passed to `collect_bound_slots_for_stage` (restoring all three RGB histogram bar charts in `histogram-sapp_d3d11.exe`); and re-verified 10/10 standard regressions bit-for-bit against Wave 37. All Wave 38 sources, compiled binaries, helper objects, and PNG captures stayed on `D:\` (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w38`, `255M`) to preserve `C:\` free space (`3.0G` free).

1. **Native Win64 D3D12 Multi-Queue Timeline Sync Proof App (`d3d12_multiqueue_timeline_app.exe`):**
   - Creates separate `DIRECT`, `COMPUTE`, and `COPY` `ID3D12CommandQueue` objects sharing one `ID3D12Fence` timeline across 6 frames (`(1, 2, 3)` on frame 0 through `(16, 17, 18)` on frame 5).
   - Stage 1 (`COPY` queue): copies structured vertex/color data (`MqVertex`, 6 vertices) from `UPLOAD` to `DEFAULT` and clears a 16-byte checksum UAV buffer from zeroed `UPLOAD` to `DEFAULT`, then calls `Signal(timelineFence, vCopy)`.
   - Stage 2 (`COMPUTE` queue): calls `Wait(timelineFence, vCopy)`, runs an SM5 compute shader (`cs_main`, `[numthreads(8,8,1)]`, dispatched `(32,32,1)`) that reads the `COPY`-staged vertex color from `t0`, writes a deterministic 256x256 `DXGI_FORMAT_R8G8B8A8_UNORM` texture (`u0`) with four calibration corners and central ring emblem, accumulates `InterlockedAdd`/`InterlockedXor` checksums and pixel count (`u1`), then calls `Signal(timelineFence, vComp)`.
   - Stage 3 (`DIRECT` queue): calls `Wait(timelineFence, vComp)`, copies both the checksum buffer and full 256x256 texture to a `READBACK` buffer, renders a perspective-tilted lit/textured 3D quad plus three timeline stage indicator bars (`COPY` blue, `COMPUTE` green, `DIRECT` amber), presents, and calls `Signal(timelineFence, vDir)`.
   - CPU waits solely on `vDir` and verifies exact checksum sum, checksum XOR, pixel count, all four texture corners, and center pixel.
   - Passed on the first run:
     - Frame 0: `fence=(1,2,3) count=65536/65536 sum=0x13f1145e/0x13f1145e xor=0xff747a74/0xff747a74 tl=0xff4044df tr=0xff74cb2c bl=0xffe3903c br=0xff34bce3 ctr=0xffcca827 ok=1`.
     - Frame 5: `fence=(16,17,18) count=65536/65536 sum=0xa3a5ffe2/0xa3a5ffe2 xor=0x66197a74/0x66197a74 tl=0xff4044df tr=0xff74cb2c bl=0xffe3903c br=0xff34bce3 ctr=0xffcca827 ok=1`.
     - `MULTIQUEUE_CHECK PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `non_black_px=480000`, `wall=1031.36ms`, `sha256=47783b3a23c5f47a`.
   - Visually inspected `d3d12_multiqueue_timeline_app.png`: crisp lit textured quad with coral-red/emerald/cobalt/amber calibration corners, gold/teal emblem, checkerboard gradient derived from staged vertex colors, and three bottom stage bars. No `d3d12_com.rs` changes were needed.

2. **D3D11 `OMSetRenderTargetsAndUnorderedAccessViews` Fix in `crates/al-hle/src/d3d11_com.rs`:**
   - Visual inspection of `histogram-sapp_d3d11.exe` against `histogram-sapp_gl.exe` caught a real rendering bug: both exited cleanly with `hle_errors=0`, yet D3D11 rendered only the rotating baboon cube without the three RGB histogram bar charts along the bottom.
   - `histogram-sapp.glsl.h` binds `cs_clear` to `u0`, pixel shader `fs_shape` to `RWByteAddressBuffer _120 : register(u1)` (for `InterlockedAdd`/`InterlockedMax` per color channel), and vertex shader `vs_display_hist` to `ByteAddressBuffer _52 : register(t0)`.
   - Root cause: `ID3D11DeviceContext` vtable slot 34 (`OMSetRenderTargetsAndUnorderedAccessViews`) was left unwired (silently dropped), `ImmediateContextState` had no `om_uavs` array, and `ensure_gfx_pso_and_emit_draw` passed `None` instead of `Some(&om_uavs)` when collecting pixel-shader bindings.
   - Fix:
     - Added `om_uavs: [Option<u64>; 64]` to `ImmediateContextState` (defaulted to `[None; 64]`, automatically reset by `ClearState`).
     - Added `ctx_om_set_render_targets_and_uavs_impl` honoring `D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL` (`u32::MAX`) and `D3D11_KEEP_UNORDERED_ACCESS_VIEWS` (`u32::MAX`) sentinels, wrapped in `cx_om_rt_uav`, and wired into `t[34]`.
     - Updated `ctx_om_set_render_targets_impl` to clear `om_uavs` per Direct3D 11 specification so subsequent non-UAV passes do not retain stale UAV hazards.
     - Passed `Some(&om_uavs)` to `collect_bound_slots_for_stage` for the pixel shader stage (`stages: 2`) in `ensure_gfx_pso_and_emit_draw`.
   - Verified after rebuilding `al-run`:
     - `histogram-sapp_d3d11_fixed.png` (`hle_calls=718`, up from `713`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1078.38ms`, `sha256=74020ca515efe63a`): all three RGB histogram bar charts (red, green, blue) render cleanly beneath the rotating baboon cube, matching `histogram-sapp_gl.exe`.

3. **28 Brand-New Unmodified Official Upstream C/C++ Binaries (22 Distinct Samples):**
   - **6 Sokol/Nuklear/microUI/`stb_image` samples x D3D11 + GLCore33 = 12 binaries** (compiled with `sokol-shdc.exe` where `.glsl` exists and Zig 0.15.2, reusing cached upstream `nuklear.h`, `microui.h`/`microui.c`/`atlas.inl`, `stb_image.h`, `sokol_fetch.h`, and `fileutil.c`): `nuklear-sapp`, `nuklear-images-sapp`, `sgl-microui-sapp`, `histogram-sapp`, `loadpng-sapp`, `icon-sapp`.
   - **16 Raylib 5.5 C examples = 16 binaries** across 5 categories (`core`, `models`, `shapes`, `text`, `textures`, compiled with `-DPLATFORM_DESKTOP` and category `resources/` copied where referenced): `core_2d_camera_split_screen`, `models_bone_socket`, `models_loading`, `models_loading_m3d`, `shapes_colors_palette`, `shapes_draw_circle_sector`, `shapes_draw_rectangle_rounded`, `shapes_draw_ring`, `shapes_lines_bezier`, `text_font_loading`, `text_font_spritefont`, `text_unicode`, `textures_draw_tiled`, `textures_gif_*` (Raylib GIF sample), `textures_image_channel`, `textures_image_rotate`.
   - Every captured PNG was inspected with `read_file`. Note on `nuklear-images-sapp`: the offscreen `sokol_gl` cube renders upside-down on GLCore33 relative to D3D11 because the sample passes raw offscreen texture coordinates directly to `nk_image()` without flipping V for OpenGL's bottom-up origin.
   - Note on `noentry-sapp`: not included in the 28 passing binaries because its upstream source includes `<Windows.h>` (capitalized) and provides a custom `WinMain`, conflicting with case-insensitive NTFS lookups for `<windows.h>`.

4. **10/10 Standard Regression Re-Verification:**
   - All 10 standard desktop and audio regressions passed with exact Wave 37 SHA256 matches across all 9 PNG captures plus `audio_decoders_probe.exe` (`SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`).

## Unit Tests Added

- `crates/al-hle/src/d3d11_com.rs`: added `entry503_d3d11_om_uav_binding_and_keep_sentinels` (verifies live `ID3D11DeviceContext` vtable slot 34, simultaneous RTV+UAV binding, `D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL`, `D3D11_KEEP_UNORDERED_ACCESS_VIEWS`, and UAV unbinding on `OMSetRenderTargets`).

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `docs/devlog/entries/0503_m12_m13_wave38_d3d12_multiqueue_nuklear_sokol_raylib.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, `crates/al-runtime`, and `xtask` were left untouched. Zero external crates added.

## Wave 38 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d12_multiqueue_timeline_app.exe` | Win64 C++ D3D12 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1031.36ms`, `fence=(1,2,3)..(16,17,18)`, `count=65536/65536`, `MULTIQUEUE_CHECK PASS`, `sha256=47783b3a23c5f47a`. Lit quad with 4 corner patches, emblem, and 3 timeline bars. |
| `nuklear-sapp_d3d11.exe` | Unmodified Sokol + Nuklear, D3D11 (`1024x768`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=36`, `wall=917.45ms`, `sha256=5ef3293ef4e729e7`. Crisp Overview window with controls and tree headers. |
| `nuklear-sapp_gl.exe` | Unmodified Sokol + Nuklear, GLCore33 (`1024x768`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1094.40ms`, `sha256=651b164644fb2c92`. Matches D3D11. |
| `nuklear-images-sapp_d3d11.exe` | Unmodified Sokol + Nuklear, D3D11 (`580x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=36`, `wall=869.38ms`, `sha256=385c752a77cbdaf2`. 4-panel offscreen cube sampler test (nearest/linear/repeat/mirror). |
| `nuklear-images-sapp_gl.exe` | Unmodified Sokol + Nuklear, GLCore33 (`580x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=946.67ms`, `sha256=69087afe76b79258`. 4-panel offscreen cube (expected native GL bottom-up UV origin). |
| `sgl-microui-sapp_d3d11.exe` | Unmodified Sokol + microUI, D3D11 (`720x540`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=36`, `wall=801.13ms`, `sha256=4823b600c816467f`. Crisp Demo, Log, and Style Editor windows with sliders and color swatch. |
| `sgl-microui-sapp_gl.exe` | Unmodified Sokol + microUI, GLCore33 (`720x540`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=837.07ms`, `sha256=b1e5667f04f1201e`. Matches D3D11. |
| `histogram-sapp_d3d11.exe` | Unmodified Sokol + `stb_image` (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=36`, `wall=1078.38ms`, `sha256=74020ca515efe63a`. Fixed via OM UAV wiring: rotating baboon cube plus all 3 RGB histogram bar charts (was missing bars, `df56351bf413fc63`). |
| `histogram-sapp_gl.exe` | Unmodified Sokol + `stb_image` (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=974.29ms`, `sha256=3f8f28262588c0b3`. Matches fixed D3D11. |
| `loadpng-sapp_d3d11.exe` | Unmodified Sokol + `stb_image` (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=36`, `wall=907.02ms`, `sha256=eadc96b5d87fe9a8`. Crisp async-fetched baboon PNG textured cube. |
| `loadpng-sapp_gl.exe` | Unmodified Sokol + `stb_image` (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=876.52ms`, `sha256=71fe96d89d8457b5`. Matches D3D11. |
| `icon-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=36`, `wall=824.51ms`, `sha256=468ee43d711e88db`. Crisp yellow debug text menu on navy backdrop. |
| `icon-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=880.72ms`, `sha256=88f9359356b33048`. Matches D3D11. |
| `core_2d_camera_split_screen.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1322.93ms`, `sha256=3609e7061d61aef5`. Split-screen 2D grids with red/blue squares and HUD labels. |
| `models_bone_socket.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=2434.33ms`, `sha256=0c9a619f0abdcd58`. Animated green character with helmet, sword, and textured wooden shield. |
| `models_loading.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1569.86ms`, `sha256=a4b19d624a1b9f42`. Textured medieval castle 3D model on grid with FPS readout. |
| `models_loading_m3d.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1147.51ms`, `sha256=443f92c16e83bd35`. M3D character mesh with red joint markers on grid. |
| `shapes_colors_palette.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=799.24ms`, `sha256=67acbc5aaf15cfe5`. Crisp 7x3 Raylib color swatch grid. |
| `shapes_draw_circle_sector.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=755.69ms`, `sha256=054d101367abec44`. Semicircle sector with sliders and mode caption. |
| `shapes_draw_rectangle_rounded.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=970.71ms`, `sha256=6b0ece508610be80`. Rounded rectangle with sliders and checkboxes. |
| `shapes_draw_ring.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=740.42ms`, `sha256=1334f42e55558ede`. Crisp filled ring with inner/outer radius sliders. |
| `shapes_lines_bezier.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=734.90ms`, `sha256=5fb9ef675266a33b`. Smooth blue cubic Bezier curve with control handles. |
| `text_font_loading.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=764.01ms`, `sha256=7384bb77d7c53c4e`. Crisp BMFont character table in crimson. |
| `text_font_spritefont.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=2071.76ms`, `sha256=e0473d3b6776ab5a`. Three distinct custom sprite fonts cleanly aligned. |
| `text_unicode.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=804.00ms`, `sha256=b2a4752c234fdf40`. Unicode emoji glyph grid with caption text. |
| `textures_draw_tiled.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=754.67ms`, `sha256=29a0cd7da8bfb66a`. Pattern selector panel and tiled diagonal stripe canvas. |
| `textures_gif_*` (Raylib GIF sample) | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=747.07ms`, `sha256=d33745d59074c150`. Animated Scarfey GIF frame 3 with delay progress bar. |
| `textures_image_channel.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=785.87ms`, `sha256=a32ab7b6ff261951`. Original sprite alongside isolated R, G, B, and A channels on checkerboard. |
| `textures_image_rotate.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=788.67ms`, `sha256=aa6076128b132cd3`. Rotated monochrome Raylib logo over black backing square. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 37). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 37). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=1196.58ms`, `sha256=1dd7182b09092002` (MATCH vs Wave 37). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 37). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=390.44ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 37). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=561.52ms`, `sha256=df4839aa9cb1db58` (MATCH vs Wave 37). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=242.71ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Wave 37). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=447.45ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 37). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=344.49ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 37). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=310.81ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1004` passed, `0` failed, `1` ignored)
- Wave 38 test binary cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w38`): `255M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); Windows `C:\` `3.0G` free; `D:\` `1.2T` free
