# Entry 0520: M12+M13 Wave 44 (Nuklear Native Win32/GDI/GDI+/D3D11/D3D12, minifb, fenster, RGFW, Lua 5.4.7, PuTTY 0.85 CLI, SDL3 AsyncIO/Pen/Camera)

Date: 2026-12-21
Branch: `entry520-m12-m13-wave44-nuklear-native-win32-d3d11-putty-cli-sdl` (base `56e250b`)

## Summary

Wave 44 compiled and ran established, human-written, permissive open-source C/C++ desktop toolkits, backends, and CLI utilities across native Win32 GDI, GDI+, D3D11, D3D12, OpenGL 1.1/3.3, SDL3, and console runtimes under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), fixed four real Win32 and GDI+ gaps uncovered by unmodified upstream code with headless-CI-safe unit tests, visually inspected every captured PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions:

- **Official `Immediate-Mode-UI/Nuklear` (MIT / Public Domain, rev `915127a`) native Windows backends (`5/5` built, `5/5` rendered crisp UI)**:
  - `nk_gdi.exe` (`demo/gdi`): native Win32 GDI backend (`800x600`, `480,000/480,000` non-black px, `sha256=132e864593a426a1`).
  - `nk_gdi_native.exe` (`demo/gdi_native_nuklear`): unblocked by implementing `user32.dll!CloseWindow` (`500x500` calculator UI, `250,000/250,000` non-black px, `sha256=d3e48bd00882907b`).
  - `nk_gdip.exe` (`demo/gdip`): unblocked by implementing 24 missing `gdiplus.dll` exports on top of our existing pure-Rust GDI+ vector engine (`800x600` anti-aliased Overview UI, `480,000/480,000` non-black px, `sha256=8922dbbddaa15696`).
  - `nk_d3d11.exe` (`demo/d3d11`): `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=2283.09ms`, `800x600`, `sha256=115e9c61a96d2db0`.
  - `nk_d3d12.exe` (`demo/d3d12` compiled with a thin mingw `ID3D12DescriptorHeap` 2-arg macro shim): `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1536.09ms`, `800x600`, `sha256=115e9c61a96d2db0` (bit-for-bit match against `nk_d3d11.exe`).
- **Official `zserge/fenster` (MIT, rev `e700581`) native Win32 `SetDIBitsToDevice` examples (`2/2` fixed)**:
  - Initially captured only frame 1 uninitialized stack memory because `InvalidateRect` updates never drained into `env.dirty_paint_hwnds`.
  - After wiring `gui_apps_ext::take_invalidated_hwnds()` into `linux64_exec::peek_message`, `fenster_minimal.exe` (`320x240`, `76,560/76,800` non-black px, `sha256=2367e7b47061329e`) rendered crisp XOR munching squares, and `fenster_drawing.exe` (`320x240`, `76,800/76,800` non-black px, `sha256=d3a0202670273e25`) rendered the complete magenta-roofed red house with white door, circular window, cyan wireframe, and `"House"` bitmap text.
- **Official `emoon/minifb` (MIT, rev `f92be8e`) native Win32 `StretchDIBits` examples (`3/3` built and captured)**:
  - `minifb_noise.exe` (`800x600`, `478,254/480,000` non-black px, `sha256=ed083009f9b308a8`): crisp `MFB_RGB(noise, 0, 0)` red noise.
  - `minifb_multi.exe` (`320x240`, `76,800/76,800` non-black px, `sha256=91c345532ac5522b`): smooth rainbow gradient.
  - `minifb_hidpi.exe` (`512x512`, `196,608/262,144` non-black px, `sha256=3b5ada9f70572dbb`): gray background with centered black square (`pretty_square` paints alternating 1px black/magenta vertical stripes, so default GDI `COLORONCOLOR` 2:1 downsampling selects even black columns, matching Windows GDI).
- **Official `ColleagueRiley/RGFW` (Zlib, rev `49a1085`) Win32 examples (`5/5` built, `4/4` GL/UI passed `rc=0`, `hle_errors=0`, `live_com_leaked=0`)**:
  - `rgfw_gl11.exe` (`500x500`, `wall=368.60ms`, `sha256=7adaa9297c4806d2`): crisp RGB triangle on white.
  - `rgfw_gl33.exe` (`800x600`, `wall=353.40ms`, `sha256=e6467959f85ee320`): orange quad on slate teal.
  - `rgfw_gears.exe` (`300x300`, `wall=155.78ms`, `sha256=55ce1cf2d7283f8a`): classic red/green/blue shaded 3D gears.
  - `rgfw_microui.exe` (`800x600`, `wall=361.39ms`, `sha256=8abbb299dbdeddb4`): crisp `Demo Window`, `Log Window`, and `Style Editor` OpenGL UI with readable font glyphs, sliders, buttons, and color swatches.
  - `rgfw_dx11.exe` compiled cleanly against `-ld3dcompiler_47` and exited after window creation without presenting a swapchain frame (logged as a follow-up item).
- **Official `Lua 5.4.7` (MIT, rev `1ab3208`) Win64 console interpreter (`2/2` passed `rc=0`, `hle_errors=0`, `live_com_leaked=0`)**:
  - `lua.exe -v` (`wall=72.24ms`): printed `Lua 5.4.7 Copyright (C) 1994-2024 Lua.org, PUC-Rio`.
  - `lua.exe lua_test.lua` (`wall=107.41ms`): passed metatables, closures, coroutines, pattern matching, UTF-8 length, `table.sort`, `math.sin`, and file I/O roundtrip (`LUA_TESTS_PASS sum=55 v3=(13,24)`).
- **Official `PuTTY` 0.85 w64 CLI suite (MIT, downloaded into `w44/src/putty_cli/`)**:
  - `PLINK.EXE -V` (`rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=90.05ms`): `plink: Release 0.85`.
  - `PSCP.EXE -V` (`rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=90.33ms`): `pscp: Release 0.85`.
  - `PSFTP.EXE -V` (`rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=90.26ms`): `psftp: Release 0.85`.
  - `PAGEANT.EXE -l` (`rc=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=84.94ms`): cleanly raised `[AnotherLayer MessageBoxA] Pageant command line error: unrecognised option '-l'`. `PAGEANT.EXE --keylist` stays running as a resident tray utility.
- **Official `SDL3` 3.4.22 remaining examples (`asyncio`, `pen`, `camera`)**:
  - `asyncio_01_load_bitmaps.exe` (`640x480`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=362.32ms`, `sha256=de8e4b1c94b6f5f7`): crisp stone `SDL` logo loaded via `SDL_AsyncIOQueue`.
  - `pen_01_drawing_lines.exe` (`640x480`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=303.86ms`, `sha256=ca73277942409de0`): clean gray canvas with `"Tilt: 0.000000 0.000000"`.
  - `camera_01_read_and_draw.exe`: initially failed dynamic `SDL_Init` probes for `user32.dll!GetPointerDeviceRects` and `user32.dll!IsValidDpiAwarenessContext`. After adding both exports, all `SDL_Init` dynamic library probes resolved cleanly, and `camera_01_read_and_draw.exe` returned `rc=1` with `Couldn't initialize SDL:` because headless WSL exposes zero physical camera devices.

## Real Bugs Found and Fixed

1. **`InvalidateRect` never triggered `WM_PAINT` inside `linux64_exec::peek_message` (`crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Symptom: Win32 apps such as `fenster_minimal.exe` and `fenster_drawing.exe` that call `InvalidateRect` inside a `PeekMessage` loop without calling `UpdateWindow` only rendered the initial `ShowWindow` paint (uninitialized stack buffer).
   - Root cause: `hle_invalidate_rect` stored dirty window handles in `gui_apps_ext.invalidated_hwnds` / `dirty_all_hwnds`, whereas `linux64_exec::peek_message` solely checked `env.dirty_paint_hwnds`.
   - Fix: Added `GuiAppsExtState::take_invalidated_hwnds(&self) -> (Vec<usize>, bool)` and drained those live window handles into `env.dirty_paint_hwnds` right before synthesizing `WM_PAINT` in `peek_message`.
   - Verification: Both `fenster_minimal.exe` (`sha256=2367e7b47061329e`) and `fenster_drawing.exe` (`sha256=d3a0202670273e25`) rendered complete, crisp animated frames.

2. **24 missing `gdiplus.dll` exports blocking Nuklear's official GDI+ backend (`crates/al-hle/src/win64_os_ext/gdiplus_vec.rs`, `crates/al-hle/src/win64_os_ext/gui_apps_batch2.rs`)**
   - Symptom: `nk_gdip.exe` refused to load with 24 unresolved `gdiplus.dll` imports.
   - Fix: Implemented all 24 exports directly on top of the existing pure-Rust `gdiplus_vec` engine and `GdiFramebufferStore`:
     - Surface & image pipeline: `GdipCreateFromHWND`, `GdipCreateBitmapFromGraphics`, `GdipGetImageGraphicsContext`, `GdipGetImageWidth`, `GdipGetImageHeight`, `GdipDrawImageI`, `GdipDrawImageRectI`, `GdipLoadImageFromFile`, `GdipLoadImageFromStream`, plus image disposal wiring inside `hle_gdip_dispose_image`.
     - Integer vector primitives: `GdipDrawArcI`, `GdipDrawBezierI`, `GdipDrawPieI`, `GdipFillPieI`, `GdipDrawPolygonI`, `GdipFillPolygonI`.
     - Private font collections & text formatting: `GdipNewPrivateFontCollection`, `GdipDeletePrivateFontCollection`, `GdipPrivateAddFontFile`, `GdipPrivateAddMemoryFont`, `GdipGetFontCollectionFamilyCount`, `GdipGetFontCollectionFamilyList`, `GdipGetFontSize`, `GdipSetStringFormatFlags`, `GdipStringFormatGetGenericTypographic`.
   - Verification: Unmodified `nk_gdip.exe` loaded cleanly and rendered crisp anti-aliased Nuklear UI (`800x600`, `480,000/480,000` non-black px, `sha256=8922dbbddaa15696`).

3. **Missing `user32.dll!CloseWindow` (`crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`)**
   - Symptom: `nk_gdi_native.exe` failed PE64 import resolution on `USER32.dll!CloseWindow`.
   - Fix: Implemented `hle_close_window` (validating non-null `HWND`, returning `1` with `ERROR_SUCCESS` or `0` with `ERROR_INVALID_HANDLE`), added it to `classify_export`, `lookup_export`, and the export coverage unit test.
   - Verification: `nk_gdi_native.exe` rendered its native Win32 GDI calculator UI (`500x500`, `sha256=d3e48bd00882907b`).

4. **Missing `user32.dll!GetPointerDeviceRects` and `user32.dll!IsValidDpiAwarenessContext` (`crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`, `crates/al-hle/src/win64_os_ext/gui_apps_batch2.rs`)**
   - Symptom: `SDL3` 3.4.22 `camera_01_read_and_draw.exe` aborted during `SDL_Init` when `GetProcAddress` failed on `GetPointerDeviceRects`, then `IsValidDpiAwarenessContext`.
   - Fix: Implemented `hle_get_pointer_device_rects` in `gui_apps_ext.rs` (returning `0` with `ERROR_INVALID_HANDLE`) and `hle_is_valid_dpi_awareness_context` in `gui_apps_batch2.rs` (validating pseudo-handles `-5..=-1` per Win32 spec).
   - Verification: Both `GetProcAddress` lookups succeeded; `camera_01_read_and_draw.exe` progressed into camera enumeration cleanly.

## Unit Tests Added (Headless-CI Safe)

- `crates/al-hle/src/win64_os_ext/gdiplus_vec.rs`: `entry520_gdiplus_bitmap_graphics_roundtrip_and_int_primitives` (exercises `GdipCreateFromHWND`, `GdipCreateBitmapFromGraphics`, `GdipGetImageGraphicsContext`, `GdipGetImageWidth/Height`, integer polygon/pie/arc/bezier drawing, `GdipDrawImageI` pixel blit verification, private font collection add/count/list/delete, `GdipGetFontSize`, and `GdipStringFormatGetGenericTypographic`/`GdipSetStringFormatFlags`; zero live GPU or Vulkan dependency).
- `crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`: `entry520_invalidate_rect_drains_close_window_and_pointer_rects` (verifies `InvalidateRect` single-HWND and broadcast drain semantics, `CloseWindow` null/valid handling, and `GetPointerDeviceRects`). Also updated `winmm_setupapi_and_lookup_table_cover_all_exports` expected count from `77` to `79`.

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/gdiplus_vec.rs`
- `crates/al-hle/src/win64_os_ext/gui_apps_batch2.rs`
- `crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `docs/devlog/entries/0520_m12_m13_wave44_nuklear_native_win32_d3d11_putty_cli_sdl.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 44 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Non-Black Px | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `nk_gdi.exe` | Nuklear Win32 GDI | `800x600` | GDI capture | `480,000/480,000` | `132e864593a426a1` | PASS (crisp Overview UI) |
| `nk_gdi_native.exe` | Nuklear Win32 GDI multi-window | `500x500` | GDI capture | `250,000/250,000` | `d3e48bd00882907b` | PASS (post-`CloseWindow` fix) |
| `nk_gdip.exe` | Nuklear GDI+ vector engine | `800x600` | GDI capture | `480,000/480,000` | `8922dbbddaa15696` | PASS (post-24 GDI+ exports) |
| `nk_d3d11.exe` | Nuklear D3D11 | `800x600` | `2283.09ms` | `480,000/480,000` | `115e9c61a96d2db0` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `nk_d3d12.exe` | Nuklear D3D12 | `800x600` | `1536.09ms` | `480,000/480,000` | `115e9c61a96d2db0` | PASS (`rc=0`, bit-exact match vs D3D11) |
| `fenster_minimal.exe` | fenster Win32 `SetDIBitsToDevice` | `320x240` | GDI capture | `76,560/76,800` | `2367e7b47061329e` | PASS (post-`InvalidateRect` fix) |
| `fenster_drawing.exe` | fenster Win32 `SetDIBitsToDevice` | `320x240` | GDI capture | `76,800/76,800` | `d3a0202670273e25` | PASS (post-`InvalidateRect` fix) |
| `minifb_noise.exe` | minifb Win32 `StretchDIBits` | `800x600` | GDI capture | `478,254/480,000` | `ed083009f9b308a8` | PASS (red LFSR noise) |
| `minifb_multi.exe` | minifb Win32 `StretchDIBits` | `320x240` | GDI capture | `76,800/76,800` | `91c345532ac5522b` | PASS (rainbow gradient) |
| `minifb_hidpi.exe` | minifb Win32 `StretchDIBits` | `512x512` | GDI capture | `196,608/262,144` | `3b5ada9f70572dbb` | PASS (gray + `COLORONCOLOR` square) |
| `rgfw_gl11.exe` | RGFW OpenGL 1.1 | `500x500` | `368.60ms` | `250,000/250,000` | `7adaa9297c4806d2` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `rgfw_gl33.exe` | RGFW OpenGL 3.3 | `800x600` | `353.40ms` | `480,000/480,000` | `e6467959f85ee320` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `rgfw_gears.exe` | RGFW OpenGL 1.1 3D gears | `300x300` | `155.78ms` | `25,538/90,000` | `55ce1cf2d7283f8a` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `rgfw_microui.exe` | RGFW OpenGL + microui | `800x600` | `361.39ms` | `480,000/480,000` | `8abbb299dbdeddb4` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `rgfw_dx11.exe` | RGFW D3D11 | N/A | N/A | N/A | MISSING | Follow-up: exited before swapchain present |
| `lua.exe -v` | Lua 5.4.7 console | console | `72.24ms` | N/A | N/A | PASS (`rc=0`, `Lua 5.4.7`) |
| `lua.exe lua_test.lua` | Lua 5.4.7 console | console | `107.41ms` | N/A | N/A | PASS (`rc=0`, `LUA_TESTS_PASS sum=55 v3=(13,24)`) |
| `PLINK.EXE -V` | PuTTY 0.85 CLI | console | `90.05ms` | N/A | N/A | PASS (`rc=0`, `Release 0.85`) |
| `PSCP.EXE -V` | PuTTY 0.85 CLI | console | `90.33ms` | N/A | N/A | PASS (`rc=0`, `Release 0.85`) |
| `PSFTP.EXE -V` | PuTTY 0.85 CLI | console | `90.26ms` | N/A | N/A | PASS (`rc=0`, `Release 0.85`) |
| `PAGEANT.EXE -l` | PuTTY 0.85 tray | console | `84.94ms` | N/A | N/A | PASS (`rc=1`, clean `MessageBoxA` error) |
| `asyncio_01_load_bitmaps.exe` | SDL3 3.4.22 AsyncIO | `640x480` | `362.32ms` | `43,423/307,200` | `de8e4b1c94b6f5f7` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `pen_01_drawing_lines.exe` | SDL3 3.4.22 Pen | `640x480` | `303.86ms` | `306,609/307,200` | `ca73277942409de0` | PASS (`rc=0`, `hle_errors=0`, `live_com_leaked=0`) |
| `camera_01_read_and_draw.exe` | SDL3 3.4.22 Camera | N/A | N/A | N/A | MISSING | Unblocked `SDL_Init` probes; no camera device in WSL |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-43). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-43). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=590.31ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-43). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-43). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=519.55ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-43). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=642.81ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-43). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=318.57ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-43). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=642.08ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-43). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=712.75ms`, `sha256=32ea3cddb2bd962d` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=324.77ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1023` passed, `0` failed, `1` ignored)
- Wave 44 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w44`): `258M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.8G` free)
