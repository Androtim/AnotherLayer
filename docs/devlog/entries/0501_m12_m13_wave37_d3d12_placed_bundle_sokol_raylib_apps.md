# Entry 0501: M12+M13 Wave 37 (D3D12 Placed-Resource Aliasing + ExecuteBundle CBV Ring, D3D11 UpdateSubresource Row-0 Fix, and 24 Unmodified Sokol/Raylib Binaries)

Date: 2026-12-21
Branch: `entry501-m12-m13-wave37-d3d12-placed-bundle-sokol-raylib-apps` (base `a63ec25`)

## Summary

Wave 37 built and ran a native Win64 C++ D3D12 placed-resource aliasing and `ExecuteBundle` CBV ring proof app (`d3d12_placed_bundle_ring_app.exe`); verified 24 brand-new unmodified official upstream C/C++ sample binaries (6 distinct Sokol samples across D3D11 and GLCore33 plus 12 distinct Raylib 5.5 examples, 18 distinct samples total); visually caught and fixed a real `al-hle` D3D11 bug in `ID3D11DeviceContext::UpdateSubresource` where row offset `y0` called `dxgi_format_row_count(format, by)` whose `.max(1)` shifted every 2D and 3D texture upload down by 1 full row (restoring row 0 in `framebuffer-sapp_d3d11.exe` and fixing `CactusViewer.exe`'s top icon row); and re-verified 10/10 standard regressions. All Wave 37 sources, compiled binaries, and PNG captures stayed on `D:\` (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w37`, `282M`) to keep `C:\` free space safe (`3.0G` free).

1. **Native Win64 D3D12 Placed-Resource Aliasing + ExecuteBundle CBV Ring App (`d3d12_placed_bundle_ring_app.exe`):**
   - Exercises `CreateHeap` across `DEFAULT`, `UPLOAD`, and `READBACK` heaps; `GetResourceAllocationInfo`; `CreatePlacedResource` with aliased `tex_a` and `tex_b` both placed at offset `0` and non-overlapping `tex_keep` placed at offset `1 MiB` inside the same `DEFAULT` heap; `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` transitions (`NULL -> tex_keep`, `NULL -> tex_a`, `tex_a -> tex_b`, `tex_b -> NULL`); placed `UPLOAD` CBV ring buffer (offset `0`) plus non-zero-offset aux `UPLOAD` buffer (offset `64 KiB`) verifying `Map`/`Unmap` offset isolation; and a placed `READBACK` buffer reading back all three textures.
   - Records a single closed 32-draw `D3D12_COMMAND_LIST_TYPE_BUNDLE` command list executed via `ExecuteBundle` every frame, pairing 256-byte-aligned dynamic CBV ring offsets (`b0`) with 16-DWORD inline root constants (`b1`) and full XOR checksum verification inside the vertex shader (emitting magenta on any mismatch).
   - Passed on the first run: `PLACED_BUNDLE_STATS a_px=(15,56,112,255) b_px=(250,173,31,255) keep_px=(245,219,56,255) aux_ok=1 rb_ok=1`, `PLACED_BUNDLE_CHECK PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=2614.39ms`, `sha256=952ff385e2b3e856`. Visually inspected the 8x4 tile grid (zero magenta pixels, crisp accent bars) and all three bottom preview panels (cyan/navy stripes for `tex_a`, amber/indigo checker for aliased `tex_b`, emerald/gold concentric rings for untouched offset-`1 MiB` `tex_keep`). No `d3d12_com.rs` changes were required.

2. **D3D11 `UpdateSubresource` Row-Offset Fix in `crates/al-hle/src/d3d11_com.rs`:**
   - Visual inspection of `framebuffer-sapp_d3d11.exe` revealed a 1-pixel solid black bar along the very top edge (`y=0` all `(0,0,0,255)`, `non_black_px=479200` vs `480000` in GLCore33), with `y=1,2,3` linearly ramping from 0% to 14%, 57%, and 100% of the plasma color.
   - A nearest-filter row diagnostic (`test_sfb_diag_{d3d11,gl}.exe`), a `prescale=2` check, and a pure D3D11 5-case repro (`d3d11_row0_repro2.exe`) isolated the issue cleanly: `initial_data` and `map_dynamic` preserved rows `0..255`, while `UpdateSubresource` (with `NULL` box, explicit `{0,0,0,320,256,1}` box, and `64x64`) wrote `(0,0,0,0)` at `y=0`, placed input row `0` at `y=1`, and dropped row `255`.
   - Root cause: `ctx_update_subresource_impl` computed `y0` with `dxgi_format_row_count(desc.format, by)` for both `Texture3D` and `Texture2D`. Because `dxgi_format_row_count` clamps `height.max(1)` for dimension sizing, passing `by == 0` returned `1` instead of `0`, shifting every immediate-context `UpdateSubresource` texture upload down by 1 row.
   - Fix: added `dxgi_format_row_offset(format, y)` returning `0` when `y == 0` and `y / 4` (for BC formats) or `y` otherwise, and switched both `Texture3D` and `Texture2D` `y0` calculations in `ctx_update_subresource_impl` to use `dxgi_format_row_offset`.
   - Verified after rebuilding `al-run`:
     - `d3d11_row0_repro2.exe`: all 5 cases preserve `y=0` through `y=255` identically.
     - `test_sfb_diag_d3d11.exe`: matches `test_sfb_diag_gl.exe` row-for-row (`y=0,1` green, `y=2,3,4` blue, `y=5..594` red, `y=595..597` cyan, `y=598,599` yellow).
     - `framebuffer-sapp_d3d11.exe`: `non_black_px=480000` (was `479200`), `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=877.97ms`, `sha256=f100792685f3757d`; top black bar completely gone and matches GLCore33 edge-to-edge.
     - `CactusViewer.exe` (D3D11 regression): intentionally shifted its icon texture up by 1 row to its true origin (`32528` pixels changed in `y=294..489`; `y=294,296` at `x=350` changed from `(26,26,26)` to white frame `(255,255,255)`).

3. **24 Brand-New Unmodified Official Upstream C/C++ Binaries (18 Distinct Samples):**
   - **6 Sokol samples x D3D11 + GLCore33 = 12 binaries** (compiled with `sokol-shdc.exe` where `.glsl` exists and Zig 0.15.2): `cmdbuf-sapp`, `debugtext-context-sapp`, `debugtext-userfont-sapp`, `drawex-sapp`, `framebuffer-sapp`, `sparse-ub-slots-sapp`. (Note: `customresolve-sapp`, `imageblur-sapp`, `shdfeatures-sapp`, `writeimage-sapp`, and `letterbox-sapp` require `cimgui.h`; `histogram-sapp` requires `stb_image.h`; `nuklear-sapp` requires `nuklear.h`; `sgl-microui-sapp` requires `microui.h`.)
   - **12 Raylib 5.5 C examples = 12 binaries** across 6 categories (`core`, `models`, `shaders`, `shapes`, `text`, `textures`, compiled with `-DPLATFORM_DESKTOP` and category `resources/` copied when referenced): `core_world_screen`, `models_animation`, `models_gpu_skinning`, `models_loading_vox`, `shaders_model_shader`, `shaders_texture_drawing`, `shapes_splines_drawing`, `shapes_top_down_lights`, `text_draw_3d`, `text_raylib_fonts`, `textures_image_kernel`, `textures_raw_data`.
   - 24/24 ran with `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, and every captured PNG was visually inspected.
   - Note on `debugtext-context-sapp`: the green face showed `03` mirrored (`frame_count=32`, `32/16+1=3`) in D3D11 and `02` mirrored (`frame_count=31`, `31/16+1=2`) in GLCore33, matching the sample's vertex UV layout and frame-counter formula identically on both backends.

4. **10/10 Standard Regression Re-Verification:**
   - 9/10 regressions matched Wave 35/36 PNG SHA256 hashes bit-for-bit (plus `audio_decoders_probe.exe` `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`).
   - `CactusViewer.exe` (D3D11) passed cleanly (`rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=579.30ms`) with the expected 1-row upward fix inside its icon frame (`sha256=1dd7182b09092002`, previously `663ba0ddcb921fc5`).

## Unit Tests Added

- `crates/al-hle/src/d3d11_com.rs`: added `entry501_d3d11_update_subresource_preserves_row_zero_and_offsets`.

## Scope & Files Changed

- `crates/al-hle/src/d3d11_com.rs`
- `docs/devlog/entries/0501_m12_m13_wave37_d3d12_placed_bundle_sokol_raylib_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.

## Wave 37 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `d3d12_placed_bundle_ring_app.exe` | Win64 C++ D3D12 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=2614.39ms`, `a_px=(15,56,112,255)`, `b_px=(250,173,31,255)`, `keep_px=(245,219,56,255)`, `aux_ok=1`, `rb_ok=1`, `PLACED_BUNDLE_CHECK PASS`, `sha256=952ff385e2b3e856`. Crisp 8x4 bundle tile grid (zero magenta) and all 3 placed panels. |
| `cmdbuf-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=33`, `wall=863.15ms`, `sha256=7d742f8467ec254a`. Shaded checkered sphere on purple background. |
| `cmdbuf-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=855.00ms`, `sha256=40e8c8c27326faf1`. Matches D3D11. |
| `debugtext-context-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=33`, `wall=881.15ms`, `sha256=e6f5d43e21546d1f`. Textured cube with offscreen debug text (`frame_count=32`, face 1 shows mirrored `03`). |
| `debugtext-context-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=902.54ms`, `sha256=bf3fae709c5269cf`. Matches D3D11 (`frame_count=31`, face 1 shows mirrored `02`). |
| `debugtext-userfont-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=33`, `wall=836.27ms`, `sha256=29f52bde644a8dcb`. Crisp 8-bit Atari rainbow glyph table on navy background. |
| `debugtext-userfont-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1523.09ms`, `sha256=eeb58a590032a307`. Matches D3D11. |
| `drawex-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=33`, `wall=840.14ms`, `sha256=5e281adac05fa210`. Base vertex + base instance gradient triangles and quads. |
| `drawex-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=892.72ms`, `sha256=10d86366471185f9`. Matches D3D11. |
| `framebuffer-sapp_d3d11.exe` | Unmodified Sokol, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=33`, `wall=877.97ms`, `sha256=f100792685f3757d` (`non_black_px=480000`). Fixed via `dxgi_format_row_offset` (was 1-px black top bar `eb2b4b3cc4823f16`, `non_black_px=479200`). |
| `framebuffer-sapp_gl.exe` | Unmodified Sokol, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=924.54ms`, `sha256=91ae3eb816c47edb`. Matches fixed D3D11. |
| `sparse-ub-slots-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=33`, `wall=774.58ms`, `sha256=d11499453d404de1`. Crisp green left and magenta right triangles with matching captions. |
| `sparse-ub-slots-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=825.19ms`, `sha256=b4182ebf10aa62e3`. Matches D3D11. |
| `core_world_screen.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=775.82ms`, `sha256=e881ce06c1fd01ae`. Red 3D cube with projected 2D label on grid. |
| `models_animation.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=846.61ms`, `sha256=6427ef8f3bdec093`. Textured IQM character mesh with red bone markers. |
| `models_gpu_skinning.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=949.99ms`, `sha256=49c8d271eaca94b0`. Smooth green GPU-skinned mesh over 3D grid. |
| `models_loading_vox.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=981.24ms`, `sha256=a0c13265cca3b221`. Crisp `chr_knight.vox` voxel model on grid with help box. |
| `shaders_model_shader.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=839.60ms`, `sha256=fd70bd50aa2690bc`. Grayscale shaded watermill 3D model + FPS HUD. |
| `shaders_texture_drawing.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=869.27ms`, `sha256=4393d88409a2aa02`. Procedural shader cubic grid pattern. |
| `shapes_splines_drawing.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=786.35ms`, `sha256=bd645d66285fe0b3`. Thick red spline polyline with GUI controls and node coordinates. |
| `shapes_top_down_lights.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=815.36ms`, `sha256=dceb0dd7e1b0b72c`. 2D shadow volumes cast from yellow light over lit checkerboard. |
| `text_draw_3d.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=815.87ms`, `sha256=663328266c5a0ff4`. Perspective 3D text laid around red cube on grid. |
| `text_raylib_fonts.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=842.99ms`, `sha256=1707762e900e1ade`. Eight distinct crisp bitmap fonts with attribution lines. |
| `textures_image_kernel.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=865.08ms`, `sha256=97a49b19757b6c40`. Four-panel convolution comparison (original, edge, blur, sharpen). |
| `textures_raw_data.exe` | Unmodified Raylib 5.5 (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=792.66ms`, `sha256=f06bf58cb7f7406c`. Procedural checker backdrop with crisp raw-loaded sprite. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 36). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 36). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=579.30ms`, `sha256=1dd7182b09092002` (expected D3D11 row-0 fix vs Wave 36 `663ba0ddcb921fc5`). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 36). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=685.00ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 36). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=596.03ms`, `sha256=df4839aa9cb1db58` (MATCH vs Wave 36). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=301.10ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Wave 36). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=465.00ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 36). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=424.74ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 36). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=315.00ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`1003` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 37 test binary cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w37`): `282M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); Windows `C:\` `3.0G` free; `D:\` `1.2T` free
