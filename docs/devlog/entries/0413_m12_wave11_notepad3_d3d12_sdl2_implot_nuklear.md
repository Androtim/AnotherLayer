# Entry 0413: M12 Wave 11 (Notepad3 Scintilla Fix, Native D3D12, ImPlot, SDL2, and Nuklear)

Date: 2026-12-20
Branch: `entry413-m12-wave11-notepad3-d3d12-sdl2-implot-nuklear` (base `fefaf6f`)

## Summary

Wave 11 root-causes and fixes the `Notepad3.exe` 7.26.602.1 hidden `Scintilla` editor pane bug discovered in Wave 4-6, wires 5 missing `gdi32.dll` imports uncovered by Nuklear GDI, and verifies **10 native C/C++ desktop and 3D Windows PE64 apps** live on Linux Wayland (WSLg + Lavapipe Vulkan 1.4, CPU-only) across **D3D12**, **D3D11**, **OpenGL 3 / WGL**, and **classic Win32 / Scintilla**.

Only `crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-hle/src/win64_os_ext/gui_apps_batch15.rs`, `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`, and this devlog were edited. Zero external crates were added, and `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `Cargo.lock` were untouched.

## Root Cause and Fixes Landed

1. **`ShowWindowAsync` wired to `WindowRuntime` (`crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Root cause: `Notepad3.exe` creates its `Scintilla` child (`0x10002`) without `WS_VISIBLE` (`style=0x44000000`), calls `ShowWindow(0x10002, SW_HIDE)` during `WM_CREATE`, and later un-hides both `0x10003` (`SysListView32`) and `0x10002` (`Scintilla`) via **`ShowWindowAsync(hwnd, SW_SHOWDEFAULT)`** (at `0x140173c50` and `0x140173c62`). Previously, `symbol_table.rs` wired `ShowWindow` to `hle_show_window`, while `ShowWindowAsync` fell through to a no-op stub in `gui_apps_batch6.rs` that ignored `nCmdShow` and always returned `1`.
   - Fix: Added `hle_show_window_async` in `linux64_exec.rs` (delegates visibility and `dirty_paint_hwnds` updates to `hle_show_window` and returns `1` for live windows, `0` otherwise) and routed `("user32.dll", "ShowWindowAsync")` to it in `symbol_table.rs` without adding a duplicate `PRE_EMIT_HLE_CATALOG` entry.

2. **Win32 bottom-to-top sibling Z-order and multi-line Scintilla readout (`crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Finding: Once `ShowWindowAsync` made both `0x10002` (`Scintilla`) and `0x10003` (`SysListView32`) visible at `(0, 1, 980x1088)`, `render_win32_toplevel_surface` painted `Editor` controls first and all other controls on top, so the empty later-created `SysListView32` completely covered `Scintilla` with a blank white rectangle.
   - Fix: Updated `render_win32_toplevel_surface` to paint non-chrome controls in Win32 bottom-to-top sibling Z-order (`.iter().rev()`, so earlier-created `Scintilla` stays above later-created sibling panes) while keeping chrome (`Toolbar`, `TabControl`, `StatusBar`) on top. Added multi-line line-numbered gutter and text rendering in `DialogControlKind::Editor`, plus read-only `SCI_GETLENGTH` (2006) / `SCI_GETTEXT` (2182) querying for visible `Scintilla` child windows with a live guest `wndproc` (capped at 16 KiB).
   - Unit test: Added `toplevel_z_order_keeps_editor_above_later_sibling_and_draws_multiline_text` (pure Rust, runs on both Linux and Windows).
   - Verified via `read_file`: `Notepad3.exe` opening `np3_sample.txt` renders title `np3_sample.txt [D:] - Notepad3`, all 7 menu items, toolbar, status bar (`Text Files`), line numbers `1-3`, active-line highlight, and all 3 document lines crisply. Blank `Notepad3.exe` renders gutter line `1` and caret cleanly.

3. **5 missing `gdi32.dll` exports for Nuklear GDI (`crates/al-hle/src/win64_os_ext/gui_apps_batch15.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Added `SetDCPenColor`, `SetArcDirection`, `Pie`, `PolyBezier`, and `GdiGradientFill`, registered once in `PRE_EMIT_HLE_CATALOG` and covered by `entry358_lookup_covers_all_batch15_exports`.
   - `nuklear_gdi.exe` now resolves all PE64 imports and presents an `800x600` window over `wl_shm`; follow-up needed to rasterize `SetDCBrushColor`/`SetDCPenColor`/`Rectangle`/`RoundRect`/`Ellipse`/`Polygon` calls into `GdiFramebufferStore` so Nuklear's GDI client surface paints non-zero pixels (Nuklear D3D11 and D3D12 both render crisply).

## Wave 11 Apps Verified Live on Linux Wayland (All Inspected via `read_file`)

All apps below exited cleanly with `rc=0`, `hle_errors=0`, and `live_com_leaked=0` (except `Notepad3.exe`, captured under `timeout 6` as a persistent GUI editor, and `nuklear_gdi.exe`, import-unblocked follow-up noted above).

| App | Stack / License | Capture | Size & SHA-256 |
| --- | --- | --- | --- |
| `Notepad3.exe` 7.26.602.1 (`np3_sample.txt`) | C/C++ Win32 + Scintilla (BSD-3-Clause) | `986x1140` live Wayland GDI, 3 readable doc lines + gutter | `3.3M`, `np3_doc_v2.png` |
| `d3d12_cube.exe` (rotating textured 3D cube) | C++ Win32 + D3D12 + `d3dcompiler_47.dll` | `800x600`, `presented=25`, checkered green/blue 3D cube | `70K`, `9655fc0150fa3fc8` |
| `imgui_dx12.exe` (Dear ImGui 1.91.9 DX12) | C++ Win32 + D3D12 + `d3dcompiler_47.dll` (MIT) | `1280x800`, `presented=30`, Hello + Demo windows, 60.1 FPS | `55K`, `9b4614d3e440aeed` |
| `nuklear_d3d11.exe` (Nuklear Overview) | C Win32 + D3D11 (Public Domain / MIT) | `800x600`, `presented=31`, byte-identical to D3D12 | `24K`, `115e9c61a96d2db0` |
| `nuklear_d3d12.exe` (Nuklear Overview) | C Win32 + D3D12 (Public Domain / MIT) | `800x600`, `presented=31`, byte-identical to D3D11 | `24K`, `115e9c61a96d2db0` |
| `nuklear_gdi.exe` (Nuklear Overview GDI) | C Win32 + GDI32 (Public Domain / MIT) | Imports resolved (5 new GDI32 exports); blank `wl_shm` surface follow-up | `800x600` (follow-up) |
| `implot_dx11.exe` (ImPlot 0.16 + ImGui 1.91.9) | C++ Win32 + D3D11 (MIT) | `1280x800`, `presented=30`, byte-identical to DX12 | `78K`, `ec9b44c62e3bd1ea` |
| `implot_dx12.exe` (ImPlot 0.16 + ImGui 1.91.9) | C++ Win32 + D3D12 (MIT) | `1280x800`, `presented=30`, byte-identical to DX11 | `78K`, `ec9b44c62e3bd1ea` |
| `implot_gl3.exe` (ImPlot 0.16 + ImGui 1.91.9) | C++ Win32 + OpenGL 3 / WGL (MIT) | `1280x800`, crisp line/shaded/bar plots + Demo window | `27f3dc455768b855` |
| `sdl2_testsprite2.exe` (D3D11 & OpenGL) | C SDL2 2.32.2 (zlib) | `640x480`, crisp sprites + diagonals on both D3D11 & WGL | D3D11 `44e4f46913338949`, GL `ad87924f1512d554` |
| `sdl2_testdraw2.exe` (D3D11) | C SDL2 2.32.2 (zlib) | `640x480`, `presented=30`, crisp lines/points/rects | `43K`, `af7fe427859702e6` |
| `sdl2_testgl2.exe` (`-DHAVE_OPENGL`) | C SDL2 2.32.2 + OpenGL WGL (zlib) | `640x480`, RGB gradient 3D cube, 775 FPS | `901K`, `dcda63eb503583f3` |

Note on `d3d12_cube.exe` first visual check: our first capture caught a row-major vs column-major HLSL bug (`float4x4 mvp;` rendered a diagonal red sliver). Changing the test shader declaration to `row_major float4x4 mvp;` immediately produced the crisp rotating checkered 3D cube. Also note `implot_dx11`/`implot_dx12` matched pixel-for-pixel (`ec9b44c62e3bd1ea`), and `nuklear_d3d11`/`nuklear_d3d12` matched pixel-for-pixel (`115e9c61a96d2db0`).

## Regression Re-Verification (7 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `Notepad4.exe` | PASS (byte-identical to Wave 5-10) | `3.4M`, `b94c2cbe1416bb64` |
| `SciTE.exe` | PASS (byte-identical to Wave 3-10) | `1.4M`, `c0bf2ab358131d31` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-10) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` | PASS (byte-identical to Wave 6-10) | `42K`, `2ea67b924fdcb4f4` |
| `cgltf-sapp_d3d11.exe` | PASS (byte-identical to Wave 9-10) | `3955aeae11c326e2` |
| `rfxgen.exe` | PASS (byte-identical to Wave 10) | `1.1M`, `78f3b2d26aabacef` |
| `imgui_win32_dx11.exe` | PASS (`rc=0`, `0` errors, `0` leaks, 20 frames) | `55K`, `4691c2265fff281d` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`827` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `79G` before, `80G` after (`877G` available, `9%` used)
