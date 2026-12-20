# Entry 0420: M12 Wave 13 (SDL3 3.2.30 4-Backend, ImGuizmo DX11/DX12/GL3, libui-ng Direct2D + Common Controls, and D3D12 MSAA/Mip/Bundle)

Date: 2026-12-20
Branch: `entry420-m12-wave13-sdl3-libuing-imguizmo-d3d12-msaa` (base `e4f7c13`)

## Summary

Wave 13 expands M12 real-world human-written C/C++ Win32, Direct2D, SDL3, and D3D12 compatibility live on Linux Wayland (WSLg + Lavapipe Vulkan 1.4, CPU-only). We built and ran official **SDL3 3.2.30** (zlib) renderer demos across **all 4 backends** (`direct3d11`, `direct3d12`, `opengl`, and `gpu` / `SDL_GPU` D3D12), official **ImGuizmo v1.92.5** (MIT) across **DX11, DX12, and OpenGL 3**, official **libui-ng** (MIT) `histogram` and `controlgallery`, and a new native Win64 **D3D12 4x MSAA + `ResolveSubresource` + 9-level mipmapped texture + `ExecuteBundle`** 3D scene.

Only files under `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were edited. Zero external crates were added, and `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `Cargo.lock` were untouched.

## Root Causes and General Fixes Landed

1. **Three missing Win32/CRT/Comctl32/UxTheme exports uncovered by `libui-ng`**
   - `ucrtbase.dll!_wtof` (`crates/al-hle/src/win64_os_ext/cli_batch3_ext.rs`, covering `api-ms-win-crt-convert-l1-1-0.dll!_wtof` via canonicalization): pure-Rust wide-string floating-point parser matching leading whitespace, optional sign, fractional digits, and optional exponent.
   - `comctl32.dll!_TrackMouseEvent` (`crates/al-hle/src/win64_os_ext/comctl_comdlg_imm_ext.rs`): forwards cleanly to existing `user32!TrackMouseEvent` state.
   - `uxtheme.dll!EnableThemeDialogTexture` (`crates/al-hle/src/win64_os_ext/dwm_uxtheme_ext.rs`): validates `hwnd` and returns `S_OK`.
   - Registered all three in `crates/al-hle/src/win64_os_ext/mod.rs` and `crates/al-runtime/src/linux64_exec/symbol_table.rs` (zero duplicate catalog entries).

2. **Direct2D `ID2D1HwndRenderTarget` frame publishing and compositing (`crates/al-hle/src/d2d1_com.rs`, `crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - `rt_end_draw_impl` previously only flushed `RenderTargetKind::Wic` bitmaps and dropped `RenderTargetKind::Hwnd` frames.
   - Added `D2d1HwndFrame` snapshot store (`snapshot_hwnd_frame` / `clear_hwnd_frame`) published on `EndDraw` for `Hwnd` render targets, preserving `B8G8R8A8` vs `R8G8B8A8` channel order.
   - Added `GdiFramebufferStore::blit_packed32_to_hdc` with alpha blending.
   - Wired `paint_linux_toplevel_window` to dispatch one `WM_PAINT` to visible non-container custom-`wndproc` leaf children that lack a published frame, and composite published Direct2D child surfaces at the window client origin `(DIALOG_FRAME_BORDER, DIALOG_FRAME_BORDER + DIALOG_CAPTION_HEIGHT + menu_h)`.

3. **Real Win32 `SetParent`, `CreateDialogIndirectParamW`, `TCM_*`, `UDM_*`, and full-body `TabControl` Z-order (`crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`, `human_cpp_batch4.rs`, `gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Hooked `SetParent(child, new_parent)` via `set_parent_hook` to move child entries inside `linux_child_windows()` so apps that construct controls under a staging/utility HWND and reparent them (`libui-ng`, etc.) render properly.
   - Replaced the `ptr::null_mut()` stub in `hle_create_dialog_indirect_param_w` with `set_create_dialog_indirect_hook` backed by `linux_create_dialog_indirect_param_w`, parsing standard `DLGTEMPLATE` / `DLGTEMPLATEEX` headers, creating the `#32770` HWND, registering `dlg_proc`, and sending `WM_INITDIALOG` with `dw_init_param`.
   - Added `SysTabControl32` message handling (`TCM_GETITEMCOUNT`, `TCM_INSERTITEMA`/`W` using SDK `0x1307`/`0x133E`, `TCM_DELETEITEM`, `TCM_GETCURSEL` returning `-1` when empty, `TCM_SETCURSEL`, and `TCM_ADJUSTRECT`).
   - Added `msctls_updown32` message handling (`UDM_SETBUDDY`, `UDM_GETBUDDY`, `UDM_SETRANGE32`, `UDM_GETRANGE32`, `UDM_SETPOS32` updating buddy edit text, and `UDM_GETPOS32`).
   - Separated full-body `TabControl` (`h > 48`) and `GroupBox` into a background pass ahead of regular controls in `render_win32_toplevel_surface` while keeping thin top tab strips (`h <= 48`), toolbars, and status bars in the chrome pass.
   - Clamped oversized child heights/widths inside compact containers (`12..=40px` tall) so spinbox edits fit cleanly inside their rows.

4. **Unit tests added (pure Rust, Windows and Linux safe)**
   - `cli_batch3_ext`: `_wtof` parsing, null handling, and export lookup.
   - `dwm_uxtheme_ext`: `EnableThemeDialogTexture` null and valid HWND checks.
   - `gdi_framebuffer`: `blit_packed32_handles_bgra_rgba_and_alpha_blend`.

## Wave 13 Apps Verified Live on Linux Wayland (All Inspected via `read_file`)

| App | Stack / License | Result & Capture Notes |
| --- | --- | --- |
| `imguizmo_dx11.exe` | C++ Win32 + ImGuizmo v1.92.5 + Dear ImGui 1.91.9 + D3D11 (MIT) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `1280x800`, grid, Translate/Rotate/Scale cubes, `ViewManipulate` cube, `sha256=a3589698c6c2e6cf` |
| `imguizmo_dx12.exe` | C++ Win32 + ImGuizmo v1.92.5 + Dear ImGui 1.91.9 + D3D12 (MIT) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `1280x800`, byte-identical to DX11 (`a3589698c6c2e6cf`) |
| `imguizmo_gl3.exe` | C++ Win32 + ImGuizmo v1.92.5 + Dear ImGui 1.91.9 + OpenGL 3 / WGL (MIT) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `1280x800`, crisp matching scene (`9d26182e5ad6fedf`) |
| `sdl3_drv_test.exe direct3d11` | C SDL3 3.2.30 + D3D11 (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, `presented=12`, crisp rects/lines/triangle/text (`428fa2b9de502551`) |
| `sdl3_drv_test.exe direct3d12` | C SDL3 3.2.30 + D3D12 (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, `presented=12`, crisp matching output (`7ca5c12924bbd600`) |
| `sdl3_drv_test.exe opengl` | C SDL3 3.2.30 + OpenGL / WGL (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, `opengl32.dll=107`, crisp matching output (`16b019b8869e9243`) |
| `sdl3_drv_test.exe gpu` | C SDL3 3.2.30 + `SDL_GPU` D3D12 (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=8`, `640x480`, `d3d12.dll=10`, `presented=12`, crisp matching output (`18478f9fdb42c6fb`) |
| `sdl3_02_primitives.exe` (D3D11) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, filled/outline rects, dots, diagonal lines (`ea10215f80ae7ee5`) |
| `sdl3_03_lines.exe` (D3D11) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, crisp tree + rainbow starburst |
| `sdl3_06_textures.exe` (D3D11 & D3D12) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, 3 stone-textured SDL logos (`107ac93fd1fd56d6`) |
| `sdl3_10_geometry.exe` (D3D11 & D3D12) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, RGB triangle + textured logos (`4d1e1b2ff5919f84`) |
| `sdl3_14_viewport.exe` (D3D11) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, tiled viewports |
| `sdl3_15_cliprect.exe` (D3D11) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, moving clipped sprite |
| `sdl3_18_debug_text.exe` (D3D11 & D3D12) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, colored/scaled bitmap text (`1264373bd6f440aa`) |
| `d3d12_msaa_mip_bundle.exe` | C++ Win64 D3D12 (`d3dcompiler_47.dll`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `800x600`, `bundleOk=1`, 4x MSAA + `ResolveSubresource` + 9-level mipmapped ground + 4 lit cubes (`f8bfe4b0f98f4b29`). MSAA 4x vs 1x diff: `4092 / 480000` (`0.85%`) edge pixels smoothed, `max_diff=139`. |
| `libui_histogram.exe` | Official libui-ng (MIT), Comctl32 + Direct2D | `646x510`, continuous GUI loop (`timeout 6`), 10 live spinbox values (`67, 61, 67, 64, 84, 21, 43, 30, 60, 66`) matching live Direct2D Dodger-blue filled histogram curve and black axes inside the classic Win32 frame. |
| `libui_controlgallery.exe` | Official libui-ng (MIT), Comctl32 + `#32770` tabs | `646x510`, continuous GUI loop (`timeout 6`), creates all 3 `#32770` tab pages and 58 controls with zero crashes; `Button`, `Entry`, label, and `SysTabControl32` tab bar visible (page-0 container layout remains bunched at `100x100` until `WM_SIZE` triggers `tabPageRelayout`). |

## Regression Re-Verification (9 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (visually verified: title bar, gutter `1-3`, all 3 lines) | `3.3M`, `1ab7bc0b581c5bdf` |
| `nuklear_gdi.exe` | PASS (byte-identical to Wave 12, visually verified) | `1.4M`, `132e864593a426a1` |
| `Notepad4.exe` | PASS (byte-identical to Wave 5-12) | `3.4M`, `b94c2cbe1416bb64` |
| `SciTE.exe` | PASS (byte-identical to Wave 3-12) | `1.4M`, `c0bf2ab358131d31` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-12) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` | PASS (`rc=0`, byte-identical to Wave 6-12, visually verified) | `42K`, `2ea67b924fdcb4f4` |
| `d3d12_offscreen_post.exe` | PASS (`rc=0`, byte-identical to Wave 12) | `188K`, `37e7898f45ae6740` |
| `imnodes_dx12.exe` | PASS (`rc=0`, byte-identical to Wave 12) | `68K`, `7281b053c6a571a0` |
| `cgltf-sapp_d3d11.exe` | PASS (`rc=0`, byte-identical to Wave 11-12) | `20K`, `d8bb094226fd15c0` |

## Follow-Up Notes

- `sdl3_drv_test.exe gpu` (`SDL_GPU` D3D12) rendered cleanly with `hle_errors=0` and `exit_code=0`, reporting `live_com_leaked=8` on shutdown; worth investigating in a future pass.
- `libui_controlgallery.exe` launches without crashing and renders page-0 controls inside `SysTabControl32`, but child container `WM_SIZE` relayout after `SetWindowPos` should be wired in a follow-up so all 58 controls expand across the `604x424` tab page.

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`829` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `80G` before, `81G` after (`876G` available, `9%` used; `w13` cache `358M`)
