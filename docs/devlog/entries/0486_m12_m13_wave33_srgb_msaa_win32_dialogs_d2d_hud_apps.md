# Entry 0486: M12+M13 Wave 33 (sRGB MSAA & Offscreen Parity, Win32 Dialogs/Controls/Timer/Menu Fixes, Real D3D11+D2D/DWrite DXGI Surface Interop, and 12 Unmodified Sokol Samples)

Date: 2026-12-21
Branch: `entry486-m12-m13-wave33-srgb-msaa-win32-dialogs-d2d-hud-apps` (base `1e7e998`)

## Summary

Wave 33 re-verifies Wave 31's `srgb-msaa-sapp_d3d11.exe` after Entry #484, closes the typeless-to-sRGB RTV and resolve promotion gap across both MSAA and offscreen `Texture2D` targets (achieving exact byte-for-byte sRGB parity with GLCore33), fixes four real Win32 UI gaps uncovered by `win32_dialogs_mdi_app.exe`, implements real `ID2D1Factory::CreateDxgiSurfaceRenderTarget` pixel interop for `d3d11_d2d_hud_overlay.exe`, verifies 12 brand-new unmodified official Sokol sample binaries, and confirms 10/10 standard regressions strictly on CPU-only WSL Lavapipe Vulkan 1.4 with zero external crates:

1. **Wave 31 `srgb-msaa-sapp_d3d11.exe` Unblocked by Entry #484 + Exact Typeless-to-sRGB Promotion:**
   - First re-run of the cached `$HOME/.cache/al-test-apps-382/apps/w31/bin/sokol/srgb-msaa-sapp_d3d11.exe` immediately confirmed Entry #484 fixed the direct swapchain resolve (`blits=31` vs Wave 31's `blits=0`, rendering the visible 4x MSAA gradient triangle instead of the solid slate-blue fallback clear).
   - Comparing pixel values against GLCore33 exposed the exact follow-up gap noted in Entry #484 (and simultaneously reproduced in Wave 33's new `srgb-offscreen-sapp_d3d11.exe`): `dev_create_rtv_impl` and `ctx_resolve_subresource_impl` in `crates/al-hle/src/d3d11_com.rs` only promoted `(28, 29)` and `(87, 91)` (`UNORM -> SRGB`), missing typeless pairs `(27, 29)` (`R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM_SRGB`) and `(90, 91)` (`B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM_SRGB`) as well as offscreen `Texture2D` targets.
   - Pre-fix `srgb-msaa-sapp_d3d11.exe` sampled linear `[(0, 6, 13), (127, 64, 64)]` vs GL `[(0, 44, 63), (187, 138, 137)]`; pre-fix `srgb-offscreen-sapp_d3d11.exe` sampled linear `[(0, 13, 6), (0, 6, 13), (126, 66, 64), (126, 66, 64)]` vs GL `[(0, 63, 44), (0, 44, 63), (186, 139, 137), (186, 139, 137)]`.
   - Extending promotion in `dev_create_rtv_impl` and `ctx_resolve_subresource_impl` to cover `(27, 29) | (28, 29) | (87, 91) | (90, 91)` on both `Texture2D` and `Texture2DMsaa` delivered **exact RGB matches** against GLCore33 on both samples with zero changes to `crates/al-rhi`.

2. **Native Win64 Win32 Dialogs, Menus, Controls & Timer (`win32_dialogs_mdi_app.exe`):**
   - Built a native Win64 C Win32 app (Zig 0.15.2) exercising `CreateMenu`/`CreatePopupMenu`/`AppendMenuW`/`SetMenu`/`DrawMenuBar`/`GetMenu`, single-line and multiline `EDIT`, `LISTBOX`, `COMBOBOX`, `SCROLLBAR` (`SetScrollInfo`/`GetScrollInfo`), `BUTTON` (push button and auto-checkbox), modeless `CreateDialogIndirectParamW`, modal `DialogBoxIndirectParamW`/`EndDialog(42)`, child canvas window, `SetTimer`/`WM_TIMER`/`KillTimer`, and GDI painting.
   - The first run surfaced four real Win32 HLE/runtime gaps (`fails=3`, `ticks=0`, `wall=4306.39ms` timeout, blank `LISTBOX`):
     1. **`SetMenu`/`GetMenu` split-brain (`gui_apps_ext.rs` + `sdl3_raylib_wgpu.rs`):** `hle_set_menu` wrote `gui_apps_ext.window_menus`, whereas `hle_get_menu` only queried `sdl3_raylib_wgpu.window_menus`. Added `GuiAppsExtState::window_menu` and consulted it first in `hle_get_menu`.
     2. **Stubbed `SetScrollInfo`/`GetScrollInfo` (`human_cpp_batch1.rs` + `gui_apps_batch13.rs`):** Added a shared `BTreeMap<(usize, i32), ScrollInfo>` store honoring `SIF_RANGE`, `SIF_PAGE`, `SIF_POS` (clamped to `[n_min, n_max]`), and `SIF_TRACKPOS`.
     3. **Missing `WM_TIMER` dispatch in `PeekMessageW` (`engine_ui_sys.rs` + `linux64_exec.rs`):** Added non-recursive `EngineUiSysState::fire_due_timers()` and invoked it inside `pump_virtual_hwnd_events`.
     4. **Missing `LISTBOX` query messages & regular-window painting (`linux64_exec.rs`):** Added `LB_GETCOUNT (0x018B)`, `LB_GETCURSEL (0x0188)`, `LB_GETTEXT (0x0189)` / `CB_GETLBTEXT (0x0148)`, `LB_GETTEXTLEN (0x018A)` / `CB_GETLBTEXTLEN (0x0149)`, plus the `DialogControlKind::ListBox` rendering branch alongside `ComboBox`.
   - Post-fix: `rc=0`, `WIN32_DIALOGS_MDI_CHECK fails=0 ticks=4 paints=1 modal_ret=42 modeless_init=1 scroll=38`, `hle_errors=0`, `live_com_leaked=0`, `wall=567.85ms`, with all 5 `LISTBOX` rows, `EDIT`, multiline `EDIT`, `COMBOBOX`, `BUTTON`, checkbox, scrollbars, GDI cards, waveform, and progress bar visibly verified.

3. **Native Win64 D3D11 + Direct2D/DirectWrite DXGI Surface HUD (`d3d11_d2d_hud_overlay.exe`):**
   - Built a Win64 C++ PE64 app (Windows SDK `10.0.22000.0` `fxc.exe` SM5 shaders, Zig 0.15.2) rendering two lit 3D D3D11 cubes with a depth buffer and compositing an offscreen `RGBA8` texture backed by `IDXGISurface` and `ID2D1Factory::CreateDxgiSurfaceRenderTarget`.
   - Pre-fix: `fac_create_dxgi_rt_impl` in `crates/al-hle/src/d2d1_com.rs` ignored the `dxgi_surface` pointer, hardcoded a `256x256` disconnected surface (`D2D_DXGI_RT_SIZE 256x256`), and never flushed rendered pixels back to D3D11. The HUD was completely missing over the 3D scene.
   - Added a refcount-cycle-free `DxgiSurfaceTarget` (`Arc<D3d11DeviceState>` + `res_id`, `width`, `height`, `dxgi_format`) and `dxgi_surface_target()` in `crates/al-hle/src/d3d11_com.rs`. Wired `fac_create_dxgi_rt_impl` to read real dimensions/format from the backing D3D11 `Texture2D` and `RenderTargetState::flush_to_wic_if_needed` to write RGBA8/BGRA8 pixels (swapping R/B when needed and flushing pending batches if already referenced) with `cpu_dirty = true` on `EndDraw()`.
   - Post-fix: `rc=0`, `D2D_DXGI_RT_SIZE 960x540`, `D3D11_D2D_HUD_DONE frames=6 rt=960x540`, `pso_compiled=2`, `presented=6`, `blits=6`, `hle_errors=0`, `live_com_leaked=0`. Visual inspection confirmed the translucent rounded-rect HUD panels, crisp DirectWrite text, blue/orange vector bar chart, green sparkline curve, and radial indicator composited cleanly over both lit 3D cubes.

4. **12 Brand-New Unmodified Official Upstream Sokol Samples:**
   - Compiled and visually verified 6 distinct unmodified samples from `floooh/sokol-samples` not tested in Waves 28-32 (`cubemaprt-sapp`, `mipmap-sapp`, `noninterleaved-sapp`, `primtypes-sapp`, `srgb-offscreen-sapp`, `uvwrap-sapp`), each for both D3D11 (`hlsl5`) and GLCore33 (`glsl430`) via `sokol-shdc.exe` inside `al-run --no-gpu` (12/12 pass with `rc=0`, `hle_errors=0`, `live_com_leaked=0`).

5. **10/10 Standard Regression Re-Verification:**
   - Re-ran all 10 standard Wayland and audio regression apps (`7zFM.exe`, `Notepad3.exe`, `CactusViewer.exe`, `sqlite3_win32_browser.exe`, `comctl32_inspector.exe`, `d3d12_imgui_workstation.exe`, `d3d12_mesh_shader_scene.exe`, `d3d12_dxr_pipeline_scene.exe`, `zig_mt_workstation.exe`, `audio_decoders_probe.exe`): 10/10 PASS and 9/9 bit-for-bit identical PNG SHA256 hashes vs Wave 32.

## Unit Tests Added

- `crates/al-hle/src/d3d11_com.rs`: `entry486_typeless_srgb_promotion_and_dxgi_surface_target` (covers `(27, 29)` `Texture2D`, `(90, 91)` `Texture2DMsaa`, and `DxgiSurfaceTarget::write_pixels` BGRA-to-RGBA swap + `cpu_dirty`).
- `crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs`: `entry486_scroll_info_roundtrip_respects_mask_and_clamps`.
- `crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`: `window_menu` assertion added to `lapce_menu_accel_icon_dc_and_coord_exports_work`.

## Scope & Files Changed

- `crates/al-hle/src/d2d1_com.rs`
- `crates/al-hle/src/d3d11_com.rs`
- `crates/al-hle/src/win64_os_ext/engine_ui_sys.rs`
- `crates/al-hle/src/win64_os_ext/gui_apps_batch13.rs`
- `crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`
- `crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs`
- `crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `docs/devlog/entries/0486_m12_m13_wave33_srgb_msaa_win32_dialogs_d2d_hud_apps.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.

## Wave 33 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `srgb-msaa-sapp_d3d11.exe` (w31 re-run) | Unmodified Sokol (`hlsl5`), D3D11 (`640x480`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `presented=31`, `wall=882.59ms`, `sha256=3c2ceb513c737b74`. Post-fix exact sRGB match with GL: bg `(0,44,63)`, tri center `(187,138,137)`. |
| `win32_dialogs_mdi_app.exe` | Win64 C Win32 (`966x610`) | `rc=0`, `fails=0`, `ticks=4`, `paints=1`, `modal_ret=42`, `modeless_init=1`, `scroll=38`, `hle_errors=0`, `wall=567.85ms`, `sha256=be003290ce3ec233`. Visually verified all 5 `LISTBOX` rows, `EDIT`, `COMBOBOX`, `BUTTON`, checkbox, scrollbars, GDI chart, and timer pill. |
| `d3d11_d2d_hud_overlay.exe` | Win64 C++ D3D11 + D2D1/DWrite (`960x540`) | `rc=0`, `rt=960x540`, `pso_compiled=2`, `presented=6`, `blits=6`, `hle_errors=0`, `live_com_leaked=0`, `wall=1008.70ms`, `sha256=57a65db7b784181d`. Visually verified translucent glass panels, vector bar chart, sparkline, status ring, and DirectWrite text over lit 3D cubes. |
| `cubemaprt-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=2593.59ms`, `sha256=e76cfa18545b640e`. Cubemap render target center cube with orbiting cubes. |
| `cubemaprt-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=734.24ms`, `sha256=4628ba3423f2665d`. Matches D3D11. |
| `mipmap-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=868.17ms`, `sha256=6afc2103a19da02c`. All 12 mipmap filter bands rendered cleanly. |
| `mipmap-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=934.84ms`, `sha256=cc86b5588e479bb4`. Matches D3D11. |
| `noninterleaved-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=717.61ms`, `sha256=deabbb126efa7c8b`. Non-interleaved vertex-stream cube. |
| `noninterleaved-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=756.29ms`, `sha256=098bcc2a6f69ad37`. Matches D3D11. |
| `primtypes-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=753.62ms`, `sha256=af3debb087d7747e`. Point grid + debugtext (D3D11 uses 1px points). |
| `primtypes-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=743.72ms`, `sha256=a959d0b5d45a396f`. 4px point grid + debugtext. |
| `srgb-offscreen-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=1025.21ms`, `sha256=4a4e484f6ac10d1e`. Post-fix exact sRGB match with GL: `[(0,63,44),(0,44,63),(186,139,137),(186,139,137)]`. |
| `srgb-offscreen-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=885.83ms`, `sha256=255507738565cb2d`. Exact RGB match with D3D11. |
| `uvwrap-sapp_d3d11.exe` | Unmodified Sokol (`hlsl5`), D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=31`, `wall=721.87ms`, `sha256=2561865aff7b6a69`. All 4 UV wrap modes exact. |
| `uvwrap-sapp_gl.exe` | Unmodified Sokol (`glsl430`), GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=750.35ms`, `sha256=5769ec15901adfc3`. Matches D3D11. |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Wave 32). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Wave 32). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=477.08ms`, `sha256=663ba0ddcb921fc5` (MATCH vs Wave 32). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `rc=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Wave 32). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=364.47ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Wave 32). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=960.40ms`, `sha256=9f0e7399d8a2e0ca` (MATCH vs Wave 32). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=347.08ms`, `sha256=0321575f716cb27f` (MATCH vs Wave 32). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=525.15ms`, `sha256=3556f49e175bcc01` (MATCH vs Wave 32). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=374.68ms`, `sha256=3899d69b8d5e1337` (MATCH vs Wave 32). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=319.06ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors, `rustc 1.100.1`)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`997` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`201` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 33 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w33`): `41M`
- WSL disk usage (`df -h /`): `87G` used, `870G` available (`10%` used)
