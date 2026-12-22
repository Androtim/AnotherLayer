# Entry 583: M12 D3D12 Bundles, RWByteAddressBuffer Atomics, ResizeBuffers, Box2D v3, and ThorVG

## Summary

Built and verified three new Win64 test programs under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w74/` against `al-run` (Lavapipe/Vulkan in WSL) branched from `main` at `37699c5`:

1. **`d3d12_guest_bundle_uav_resize_app.exe`**: End-to-end D3D12 suite testing `RWByteAddressBuffer` compute atomics (`InterlockedAdd`) with UAV barrier and readback, reusable `D3D12_COMMAND_LIST_TYPE_BUNDLE` (`ExecuteBundle`) with pixel readback, and live `IDXGISwapChain3::ResizeBuffers` across `512x512 -> 800x600 -> 640x480`.
2. **`box2d_tower_app.exe`**: Real Erin Catto `Box2D` v3 (MIT, C17) rigid-body physics simulation stepping 120 ticks of a 15-box 5-row pyramid struck by 3 restitution spheres, drawn via Win32 GDI polygons, ellipses, and text.
3. **`thorvg_svg_app.exe`**: Real `ThorVG` 1.2.0 (MIT, C++17) software vector rasterizer rendering a multi-path SVG scene with linear and radial gradients, cubic Bezier curves, `<clipPath>`, rotation transform, and alpha compositing into a `640x480` Win32 GDI window via `StretchDIBits`.

While inspecting the captured `box2d_tower_app.png`, we caught a real Win32 GDI clipping bug: when a rotated polygon moved past the right or bottom edge of the painted `640x480` window surface without an explicit `IntersectClipRect`, `hle_polygon` expanded the `GdiSurface` bounds and exposed uninitialized black padding. We fixed `hle_polygon` in `crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs` to clip to the existing surface bounds when no explicit DC clip rect is set, and added a headless-safe unit test (`polygon_clips_to_existing_surface_bounds_when_unclipped`).

## Test Results

### 1. D3D12 Bundle + UAV Atomics + ResizeBuffers (`d3d12_guest_bundle_uav_resize_app.exe`)

- Compiled with `fxc.exe` (SM5.0 `cs_uav_sum`, `vs_tri`, `ps_tri`) and `zig c++` (`x86_64-windows-gnu`, `-O2`, `-std=c++17`).
- Ran under `al-run` (`llvmpipe`, Wayland swapchain, `wall=460.71ms`, `hle_calls=108`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `recreates=2`, `presented=3`, `quad_fallbacks=0`).
- Checks:
  - `UAV_ATOMICS`: `sum=2016 expected=2016 bad_slots=0` [PASS]
  - `EXECUTE_BUNDLE`: `center=(40,210,120,255) corner=(18,24,48,255)` [PASS]
  - `SWAPCHAIN_STAGE_0`: `req=512x512 desc=512x512` [PASS]
  - `SWAPCHAIN_STAGE_1`: `req=800x600 desc=800x600` [PASS]
  - `SWAPCHAIN_STAGE_2`: `req=640x480 desc=640x480` [PASS]
- Capture PNG (`d3d12_guest_bundle_uav_resize_app.png`, `sha256=c6952237acab72e7`, `512x512`, `non_black_px=262144`) was visually inspected: sharp emerald bundle-rendered triangle with amber corner marker on dark navy. Note: the Wayland swapchain window stayed at `512x512` before exit even though `recreates=2` and `GetDesc()` reported `800x600` and `640x480`.

### 2. Real Human-Written C/C++ Visual Apps

- **`box2d_tower_app.exe` (Box2D v3, MIT, compiled with `zig cc` C17):**
  - `ticks=120 boxes=15 moved=5 max_disp=16.668 contacts=62 hits=46 ball0=(-1.24,3.37) finite=1` [PASS]
  - `exit_code=0`, `hle_calls=6475`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `wall=790.17ms`.
  - Visual inspection caught the unclipped polygon expansion bug on the purple top box that flew past the `640x480` edge; fixed in `human_cpp_batch1.rs` and re-verified.
- **`thorvg_svg_app.exe` (ThorVG 1.2.0, MIT, compiled with `zig c++` C++17, `-DTVG_STATIC=1`):**
  - `non_bg=212736/307200 corner=#f4f1ea sky=#264978 sun=#fff4bd wave=#0b9ecb` [PASS]
  - `exit_code=0`, `hle_calls=767`, `hle_errors=0`, `live_com_leaked=0`, `wx_violations=0`, `relocs=2740`, `seh_entries=2245`, `imports=135` (`unresolved=0`), `wall=690.97ms`.
  - Visual inspection confirmed crisp anti-aliased Bezier mountains and clouds, smooth linear sky and wave gradients, radial sun glow, rounded `<clipPath>`, rotated emblem badge, and translucent teal ring compositing cleanly.

## Regression Suite (10 Standard Apps)

- `7zFM`: `sha256=a33a16ffb6d066dc` (event-loop timeout `124` after PNG capture)
- `Notepad3`: `sha256=1039bcb503800e46` (event-loop timeout `124` after PNG capture)
- `CactusViewer`: `rc=0`, `sha256=1dd7182b09092002`, `hle_errors=0`, `live_com_leaked=17`, `presented=4`, `wall=607.05ms`
- `sqlite3_win32_browser`: `sha256=b1f17f4868905aec`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` (event-loop timeout `124` after PNG capture)
- `comctl32_inspector`: `rc=0`, `sha256=afacc6e5f831f0f8`, `hle_errors=0`, `live_com_leaked=0`, `wall=546.55ms`
- `d3d12_imgui_workstation`: `rc=0`, `sha256=df4839aa9cb1db58`, `hle_errors=0`, `live_com_leaked=0`, `presented=14`, `wall=722.79ms`
- `d3d12_mesh_shader_scene`: `rc=0`, `sha256=4ec3ecd37ed86011`, `hle_errors=0`, `live_com_leaked=0`, `presented=6`, `wall=372.14ms`
- `d3d12_dxr_pipeline_scene`: `rc=0`, `sha256=3556f49e175bcc01`, `hle_errors=0`, `live_com_leaked=0`, `presented=4`, `wall=573.34ms`
- `zig_mt_workstation`: `rc=0`, `sha256=4a32a28b1bed7f12`, `hle_errors=0`, `live_com_leaked=0`, `wall=656.56ms`
- `audio_decoders_probe`: `rc=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=412.96ms`

## Verification

- WSL `cargo fmt --all -- --check`: PASS
- WSL `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS
- WSL `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- WSL `cargo test -p al-hle --lib -q`: PASS (`1048 passed; 0 failed; 1 ignored` in `10.83s`)
- Windows `xtask policy` and `xtask devlog-check`: run before local commit.
