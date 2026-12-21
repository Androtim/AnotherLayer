# Entry 0507: M12+M13 Wave 39 (Official PuTTY, Unmodified Dear ImGui DX11, D3D11 Cubemap SRV Fix, IsWindowEnabled Coherence, and 32 New Sokol/Raylib Binaries)

Date: 2026-12-21
Branch: `entry507-m12-m13-wave39-putty-imgui-sokol-raylib-apps` (base `4dc2f68`)

## Summary

Wave 39 tested established, human-written, permissive C/C++ Windows desktop software directly under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- Official upstream **PuTTY** binaries (`putty.exe`, `puttygen.exe`, `pterm.exe`, MIT license) captured via `AL_GDI_CAPTURE_PATH`.
- Official unmodified upstream **Dear ImGui 1.91.9 `example_win32_directx11.exe`** compiled straight from `ocornut/imgui` (`main.cpp` + `imgui_impl_win32.cpp` + `imgui_impl_dx11.cpp`).
- **8 unmodified Sokol sample binaries** (4 samples x D3D11 and GLCore33): `sgl-context-sapp`, `sgl-sapp`, `fontstash-layers-sapp`, and `cubemap-jpeg-sapp`.
- **24 unmodified official Raylib 5.5 C examples** (15 `shaders_*` + 9 `models_*`), with 23/24 visually clean and 1 upstream Raylib shader bug identified via visual inspection (`shaders_mesh_instancing`).
- Caught and fixed **two real `al-hle` bugs**:
  1. **D3D11 Cubemap SRV dimension and slice range (`crates/al-hle/src/d3d11_com.rs`)**: `cubemap-jpeg-sapp_d3d11.exe` rendered upside-down scrambled sky/ground tiles instead of a seamless panorama because `dev_create_srv_impl`, `srv_subresource_range`, and `collect_bound_slots_for_stage` dropped `D3D11_SRV_DIMENSION_TEXTURECUBE` (`9`) and `D3D11_SRV_DIMENSION_TEXTURECUBEARRAY` (`10`) back to `TEXTURE2D` (`4`) with `array_size = 1`. Fixed all three paths so `al-rhi` creates `VK_IMAGE_VIEW_TYPE_CUBE` / `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY` with the full 6 (or `num_cubes * 6`) slices. Visually re-verified `cubemap-jpeg-sapp_d3d11_fixed.png` matches GLCore33.
  2. **Win32 `IsWindowEnabled` coherence (`crates/al-hle/src/win64_os_ext/cli_batch24_ext.rs` and `sdl3_raylib_wgpu.rs`)**: Inspecting `puttygen.exe` and `putty.exe` showed `hle_is_window_enabled` ignored `disabled_hwnds` and always returned `1` for any non-null handle. Exposed `Sdl3RaylibWgpuState::is_window_disabled` and wired `hle_is_window_enabled` to honor it. (Full disabled-button etching inside `gdi_raster.rs` requires threading `enabled` through `DialogPaintControl` in `al-runtime/src/linux64_exec.rs`, left as a follow-up outside this wave's strict non-overlap scope.)
- Re-verified **10/10 standard regressions** bit-for-bit against Waves 37 and 38.
- Kept all Wave 39 sources, binaries, helper objects, and PNG captures strictly on `D:\` (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w39`, `772M`), leaving `C:\` at `3.0G` free and WSL `/` at `89G` used (`868G` free, `10%`).

## Real Bugs Found and Fixed

1. **D3D11 Cubemap SRV (`crates/al-hle/src/d3d11_com.rs`)**
   - Visual inspection of `cubemap-jpeg-sapp_d3d11.png` (`sha256=608044e0878a802a`) against `cubemap-jpeg-sapp_gl.png` (`sha256=825cfb9df117c12d`) immediately exposed a severe defect: GLCore33 rendered a seamless beach horizon skybox, while D3D11 rendered inverted sky and rock quadrants.
   - Root cause:
     - `dev_create_srv_impl` defaulted `p_desc == NULL` views on `D3D11_RESOURCE_MISC_TEXTURECUBE` (`0x4`) textures to `view_dimension = 4` (`TEXTURE2D`) instead of `9` (`TEXTURECUBE`) or `10` (`TEXTURECUBEARRAY`). (Also added `5` for non-cube `array_size > 1`.)
     - `srv_subresource_range` fell through to `_ => (0, total_mips, 0, 1)` for `view_dimension` `9` and `10`, collapsing cubemap SRVs to a single slice.
     - `collect_bound_slots_for_stage` mapped only `5 => 5` and `8 => 8`, rewriting `9` and `10` back to `4`.
   - Fix: Added full `view_dimension` `9` and `10` handling across all three functions. Existing `al-rhi` code already supports `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`, `VK_IMAGE_VIEW_TYPE_CUBE`, and `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY`.
   - Verification: After rebuilding `al-run`, `cubemap-jpeg-sapp_d3d11_fixed.png` (`sha256=7083f8bbb4777527`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`) renders the seamless beach panorama matching GLCore33.

2. **Win32 `IsWindowEnabled` (`crates/al-hle/src/win64_os_ext/cli_batch24_ext.rs`, `sdl3_raylib_wgpu.rs`)**
   - Root cause: `hle_is_window_enabled` returned `i32::from(!hwnd.is_null())`, ignoring calls to `EnableWindow(hwnd, FALSE)` recorded in `Sdl3RaylibWgpuState::disabled_hwnds`.
   - Fix: Added `Sdl3RaylibWgpuState::is_window_disabled(&self, hwnd: u64) -> bool` (plus a `#[cfg(test)]` helper `set_window_disabled_for_test`) and checked it in `hle_is_window_enabled`.
   - Follow-up notes from official PuTTY visual inspection (outside this wave's `al-runtime` scope):
     - `puttygen.exe` renders `Save public key` and `Save private key` as normal enabled buttons instead of grayed-out text; `putty.exe` shows the `Telnet` dropdown as enabled when `SSH` is selected. Threading `WS_DISABLED` into `DialogPaintControl` requires editing `crates/al-runtime/src/linux64_exec.rs`.
     - `putty.exe` and `pterm.exe` stay in a tight CPU message loop (hitting `timeout 45`, `rc=124`) rather than exiting on `--max-frames 3`; `pterm.exe` showed an empty `About PuTTY` dialog.
     - `puttygen.exe` exited cleanly via `ExitProcess` with `exit_code=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=229.03ms`.

3. **Upstream Raylib Shader Finding (`shaders_mesh_instancing`)**
   - Visual inspection caught `shaders_mesh_instancing.png` showing solid `RAYWHITE` with only `484 FPS`.
   - Diagnostic test (drawing a solid green 20x20x20 cube at origin via `DrawCube`) proved the 10,000 instanced cubes ARE rasterized into the depth buffer (punching cutouts through the green cube).
   - Root cause is in Raylib 5.5's own sample shader pair: `lighting_instancing.vs` comments out `fragColor = vertexColor;`, leaving `fragColor` uninitialized (`vec4(0.0)` on Mesa/Lavapipe GLSL 4.50), while `lighting.fs` multiplies `colDiffuse * fragColor` and outputs `alpha = 0.0` (depth written, color blended out over `RAYWHITE`). Zero `al-hle` bugs involved.

## Unit Tests Added

- `crates/al-hle/src/d3d11_com.rs`: `entry507_d3d11_cubemap_srv_dimension_and_slice_range` (strictly uses `make_synthetic_d3d11_device_and_ctx`, safe for headless `ubuntu-latest` CI; covers default null-desc cubemap SRV `view_dimension = 9`, explicit `MostDetailedMip`/`MipLevels` range with 6 slices, `collect_bound_slots_for_stage` propagation, and `TEXTURECUBEARRAY` `view_dimension = 10` with 2 cubes -> 12 slices).
- `crates/al-hle/src/win64_os_ext/cli_batch24_ext.rs`: `entry507_is_window_enabled_respects_disabled_set` (verifies null handle returns 0, enabled handle returns 1, disabled handle returns 0, re-enabled handle returns 1).

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/win64_os_ext/cli_batch24_ext.rs`
- `crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`
- `docs/devlog/entries/0507_m12_m13_wave39_putty_imgui_sokol_raylib.md`

`crates/al-hle/src/d3d12_com.rs`, `crates/al-rhi/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 39 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `putty.exe` | Official MIT Win32 native | `rc=124` (loop), `sha256=5d26e9fc902f8868`. Crisp `PuTTY Configuration` dialog: treeview (`Session` selected), Host Name/Port edits, SSH/Serial/Other radios, `Telnet` combo, Saved Sessions listbox (`Default Settings`), Load/Save/Delete/About/Open/Cancel buttons, mnemonic underlines. |
| `puttygen.exe` | Official MIT Win32 native | `rc=1` (`ExitProcess`, `hle_errors=0`, `live_com_leaked=0`, `wall=229.03ms`), `sha256=913324d6b694ffe7`. Crisp `PuTTY Key Generator` dialog (`No key.`, Generate/Load/Save buttons, RSA/DSA/ECDSA/EdDSA/SSH-1 radios, `2048` edit). Follow-up: disabled button styling. |
| `pterm.exe` | Official MIT Win32 native | `rc=124` (loop), `sha256=91bed60735cada4e`. Opens empty `About PuTTY` dialog with View Licence / Visit Web Site / Close buttons. |
| `example_win32_directx11.exe` | Unmodified Dear ImGui 1.91.9 Win32+DX11 (`1280x800`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=4`, `wall=360.52ms` (re-check `483.77ms`, `sha256=1679bf006ff47e58`; initial `sha256=e73835449c21da5b`). Pixel-perfect `Hello, world!` and `Dear ImGui Demo` windows. |
| `sgl-context-sapp_d3d11.exe` | Unmodified Sokol (`sokol_gl`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=7`, `wall=306.30ms`, `sha256=af507e2b517a58fa`. Offscreen rotating diamond-gradient cube on sky-blue backdrop. |
| `sgl-context-sapp_gl.exe` | Unmodified Sokol (`sokol_gl`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=353.82ms`, `sha256=0b52e163d063aa65`. Matches D3D11 (native GL bottom-up offscreen V orientation). |
| `sgl-sapp_d3d11.exe` | Unmodified Sokol (`sokol_gl`), D3D11 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=7`, `wall=250.60ms`, `sha256=1f5fb07bd2452088`. All 4 quadrants crisp (triangle, quad, nested cubes, green checkerboard). |
| `sgl-sapp_gl.exe` | Unmodified Sokol (`sokol_gl`), GLCore33 (`512x512`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=284.90ms`, `sha256=da6edd08b29a04f6`. Matches D3D11. |
| `fontstash-layers-sapp_d3d11.exe` | Unmodified Sokol + fontstash, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=9`, `wall=338.21ms`, `sha256=4cad49f48152c721`. Crisp `Background` behind translucent RGB triangle and `Foreground` in front. |
| `fontstash-layers-sapp_gl.exe` | Unmodified Sokol + fontstash, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=384.18ms`, `sha256=60a4e65be59d186a`. Matches D3D11. |
| `cubemap-jpeg-sapp_d3d11.exe` | Unmodified Sokol + `stb_image`, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=13`, `wall=1437.07ms`, `sha256=7083f8bbb4777527`. Fixed via cubemap SRV `view_dimension=9` / `array_size=6` (before: scrambled `608044e0878a802a`). Seamless beach panorama matching GL. |
| `cubemap-jpeg-sapp_gl.exe` | Unmodified Sokol + `stb_image`, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=557.51ms`, `sha256=825cfb9df117c12d`. Seamless beach panorama. |
| `models_billboard.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=303.31ms`, `sha256=1938ddfca564b97b`. Textured billboard sprites on 3D grid. |
| `models_cubicmap.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=311.30ms`, `sha256=691c0f009eae7db4`. Textured cubicmap voxel maze with atlas preview. |
| `models_draw_cube_texture.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=301.52ms`, `sha256=acd8ea24ba7baa45`. Sub-region UV-mapped cubes on grid. |
| `models_geometric_shapes.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=297.75ms`, `sha256=af280ee19e3c1326`. Solid and wireframe 3D primitives cleanly depth-sorted. |
| `models_heightmap.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=318.13ms`, `sha256=40440ec109652d9a`. Crimson heightmap mesh with grayscale map preview. |
| `models_mesh_generation.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=303.44ms`, `sha256=0d1fa33500403172`. Procedural plane mesh with red/green checker texture. |
| `models_rlgl_solar_system.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=299.65ms`, `sha256=bb6a22c4e6a97f4d`. Sun, Earth, orbit ring, and moon on grid. |
| `models_skybox.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=421.41ms`, `sha256=02b10f5641ea766c`. Soft cloud skybox over ground grid. |
| `models_waving_cubes.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=307.85ms`, `sha256=0971489010281ba5`. Dense field of rainbow waving 3D cubes. |
| `shaders_basic_lighting.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=386.63ms`, `sha256=c947da0634005e6b`. 4 colored point lights illuminating cube and grid. |
| `shaders_basic_pbr.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=621.64ms`, `sha256=8ef7cdae53738dcb`. Rusty car model with PBR reflections and 4 colored lights on brick floor. |
| `shaders_custom_uniform.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=381.26ms`, `sha256=d401a84985566aaf`. Barracks scene with render-texture swirl distortion and overlay text. |
| `shaders_deferred_render.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=365.11ms`, `sha256=77787a081dc8e586`. Deferred G-buffer lighting across floating cubes. |
| `shaders_eratosthenes.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=346.91ms`, `sha256=50e273c8f0e5dd99`. Prime sieve pixel shader output. |
| `shaders_fog.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=331.50ms`, `sha256=bbd3bd11bc56841b`. Exponential fog shading across textured tori, cube, and sphere. |
| `shaders_julia_set.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=327.53ms`, `sha256=bfc09447ea4b0b25`. Crisp Julia fractal with rainbow boundary and HUD legend. |
| `shaders_mesh_instancing.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=343.50ms`, `sha256=7c7c097a350534f8`. Upstream sample shader leaves `fragColor` uninitialized in `lighting_instancing.vs` (depth-tested cutout confirmed via diagnostic cube). |
| `shaders_postprocessing.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=428.64ms`, `sha256=b35377121659159f`. Church 3D model under grayscale postprocess shader. |
| `shaders_raymarching.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=396.84ms`, `sha256=c84f5f7ac3fca8fa`. Full SDF raymarching scene with soft shadows and reflections. |
| `shaders_spotlight.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=313.82ms`, `sha256=58c00bf5a701b1ab`. Dual spotlight cones illuminating scrolling sprites and starfield. |
| `shaders_texture_outline.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=358.38ms`, `sha256=e51876729ee33b9f`. Crisp 2 px red outline shader around character sprite. |
| `shaders_texture_tiling.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=370.24ms`, `sha256=7343e1bd3bb0c91b`. Tiled texture UV cube on 3D grid. |
| `shaders_texture_waves.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=368.89ms`, `sha256=611c27952f963a75`. Wave-distorted starfield backdrop. |
| `shaders_vertex_displacement.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=418.63ms`, `sha256=226cb6bf5fc2e364`. Smooth animated Perlin terrain displacement mesh. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37/38). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37/38). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=463.78ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37/38). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37/38). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=468.57ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37/38). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=703.66ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37/38). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1203.44ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37/38). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=560.56ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37/38). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=431.21ms`, `sha256=3899d69b8d5e1337` (MATCH vs Waves 37/38). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=327.66ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1006` passed, `0` failed, `1` ignored)
- Wave 39 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w39`): `772M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); Windows `C:\` `3.0G` free; `D:\` `1.2T` free
