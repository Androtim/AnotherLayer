# Entry 0416: M12 Wave 12 (Nuklear GDI Rasterization Fix, Rich Native D3D12, SDL2, and ImNodes)

Date: 2026-12-20
Branch: `entry416-m12-wave12-nuklear-gdi-d3d12-sdl2-imnodes-fltk` (base `ada2678`)

## Summary

Wave 12 root-causes and fixes the `nuklear_gdi.exe` blank client surface from Wave 11 (fixing general Win32 GDI typed object selection, memory-DC `BitBlt`/`StretchBlt` preservation, `GetSysColorBrush` / system brush resolution, `WS_CHILD` top-level surface isolation, and clipped GDI primitive rasterization with zero app-name hacks), and verifies **11 new native C/C++ Win64 desktop and 3D apps** live on Linux Wayland (WSLg + Lavapipe Vulkan 1.4, CPU-only) across **GDI32**, **D3D12** (instanced lit 3D + depth, compute-to-graphics UAV, offscreen RTV post-processing), **D3D11**, **OpenGL 3 / WGL**, and **SDL2 2.32.2**.

Only files under `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were edited. Zero external crates were added, and `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `Cargo.lock` were untouched.

## Root Causes and Fixes Landed

1. **Typed GDI DC object selection and memory-DC `BitBlt`/`StretchBlt` (`crates/al-hle/src/win64_os_ext/crt_gdi_ext.rs`, `crates/al-hle/src/win64_os_ext/godot_batch4.rs`, `crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`)**
   - Root cause 1: `GdiDcState` stored only a single `selected_obj` slot. Selecting `DC_PEN`, `DC_BRUSH`, or a font after `SelectObject(memory_dc, bitmap)` overwrote the selected bitmap handle, causing `BitBlt` to find no bitmap and silently copy zero pixels.
   - Root cause 2: GDI drawing primitives write into `GdiFramebufferStore[memory_dc]`, but `hle_gdi32_bit_blt` ignored `GdiFramebufferStore` whenever `selected_obj` held a compatible bitmap.
   - Fix: Added per-DC typed slots (`selected_brush`, `selected_pen`, `selected_font`, `dc_brush_color`, `dc_pen_color`, `clip_rect`, and `gdi_dc_stacks` for `SaveDC`/`RestoreDC`) in `godot_batch4.rs`. Updated `hle_gdi32_select_object` so non-bitmap selections never overwrite `dc.selected_obj`, and updated `hle_gdi32_bit_blt` / `hle_stretch_blt` to copy rendered `GdiFramebufferStore` surfaces cleanly (with nearest-neighbor scaling in `blit_hdc_to_hdc_scaled`) while keeping the direct `CreateDIBSection` pixel fast path intact.

2. **Clipped GDI primitive rasterizers and `ETO_OPAQUE` / pen / system brush resolution (`crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `gui_apps_batch15.rs`, `gui_apps_ext.rs`, `gui_apps_batch2.rs`, `gui_apps_batch7.rs`, `human_cpp_batch1.rs`, `human_cpp_batch4.rs`)**
   - Added pure-`std` clipped rasterizers in `gdi_raster.rs`: `draw_line_thick`, `draw_rect_with_brush_pen`, `draw_round_rect`, `draw_ellipse`, `draw_polyline`, `draw_polygon` (even-odd scanline fill), `draw_pie`, `draw_poly_bezier` (cubic flattening), `fill_gradient_triangle`, and `fill_gradient_rect`.
   - Wired `SaveDC`, `RestoreDC`, `SetDCBrushColor`, `SetDCPenColor`, `Pie`, `PolyBezier`, `GdiGradientFill`, `Rectangle`, `RoundRect`, `Ellipse`, `LineTo`, `Polyline`, `Polygon`, `SelectClipRgn`, `IntersectClipRect`, and `ExtCreatePen` to the real DC state (no new catalog exports, zero duplicates).
   - Fixed `hle_ext_text_out_w` so `ETO_OPAQUE` fills `lprect` when present without forcing opaque glyph cells when `lprect` is null and `bk_mode == TRANSPARENT`, and intersected with the active DC clip rectangle.
   - Extended `lookup_brush_colorref` in `godot_batch4.rs` to resolve both `GetSysColorBrush` synthetic tokens (`0x5B00_0001 + n * 0x10`) and standard Win32 `(HBRUSH)(COLOR_* + 1)` tokens (`1..=31`).
   - Added unit test `gdi_primitives_and_dc_state_roundtrip_render_clipped_pixels` (pure Rust, runs on both Linux and Windows).

3. **`WS_CHILD` top-level Wayland surface guard (`crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Finding from visual regression audit: after fixing `BitBlt` and GDI primitive rasterization, `SciTE.exe`'s child pane `SciTEWindowContent` (`0x10002`, `WS_CHILD`) drew its 1px border onto an uninitialized child DC and called `present_and_capture_hdc`, overwriting the top-level `SciTEWindow` capture (`0x10001`) with a black frame and white right edge.
   - Fix: Tracked `WS_CHILD` window handles via `set_child_hwnd` / `is_child_hwnd` and skipped top-level Wayland presentation and `AL_GDI_CAPTURE_PATH` writes for child HWNDs. `SciTE.exe` immediately returned to byte-identical `c0bf2ab358131d31`.

## Wave 12 Apps Verified Live on Linux Wayland (All Inspected via `read_file`)

All apps below exited cleanly with `rc=0`, `hle_errors=0`, and `live_com_leaked=0` (except `nuklear_gdi.exe`, captured under `timeout 5` as a continuous GUI loop).

| App | Stack / License | Capture | Size & SHA-256 |
| --- | --- | --- | --- |
| `nuklear_gdi.exe` (Nuklear Overview GDI) | C Win32 + GDI32 (Public Domain / MIT) | `800x600`, readable `Overview` window, slider, progress bar, checkbox, filled triangles | `1.4M`, `132e864593a426a1` |
| `d3d12_instanced_lit.exe` (12 instanced lit cubes + golden pyramid + checkered ground) | C++ Win32 + D3D12 + `d3dcompiler_47.dll` | `800x600`, `presented=30`, `D32_FLOAT` depth, CB ring, Blinn-Phong materials | `9615a734a1f17ae4` |
| `d3d12_compute_to_gfx.exe` (compute `RWTexture2D` UAV -> barrier -> graphics quad) | C++ Win32 + D3D12 (`cs_5_0`/`vs_5_0`/`ps_5_0`) | `800x600`, `presented=25`, concentric ripples, 16 glowing particles, gold ring | `0494508950eab4ec` |
| `d3d12_offscreen_post.exe` (offscreen RTV 3D -> barrier -> split-screen post-process) | C++ Win32 + D3D12 + `d3dcompiler_47.dll` | `800x600`, `presented=25`, raw left vs chromatic offset + glow + grade + vignette right | `37e7898f45ae6740` |
| `sdl2_testrendertarget.exe` (D3D11) | C SDL2 2.32.2 (zlib) | `640x480`, `presented=30`, stone-textured SDL logo + smiley icon | `cd9f2e72616b3051` |
| `sdl2_testgeometry.exe` (D3D11, untextured & `--use-texture`) | C SDL2 2.32.2 (zlib) | `640x480`, `presented=30`, crisp RGB triangle & smiley-textured triangle | `113b1da7dfb35dc3`, `38db901ecba11853` |
| `sdl2_testgeometry.exe` (OpenGL WGL) | C SDL2 2.32.2 + WGL (zlib) | `640x480`, `rc=0`, crisp RGB triangle matching D3D11 | `901K`, `sdl2_testgeometry_gl.png` |
| `sdl2_testviewport.exe` (D3D11) | C SDL2 2.32.2 (zlib) | `640x480`, `presented=4`, `(300,300 250x250)` viewport box, diagonals, sprite | `c0acd7d1e163a974` |
| `sdl2_testscale.exe` (D3D11) | C SDL2 2.32.2 (zlib) | `640x480`, `presented=30`, stone-textured SDL logo + smiley icon | `cd9f2e72616b3051` |
| `imnodes_dx11.exe` (ImNodes + Dear ImGui 1.91.9) | C++ Win32 + D3D11 (MIT) | `1280x800`, `presented=30`, 4 colored nodes, Bezier links, sliders, MiniMap | `66K`, `7281b053c6a571a0` |
| `imnodes_dx12.exe` (ImNodes + Dear ImGui 1.91.9) | C++ Win32 + D3D12 (MIT) | `1280x800`, `presented=30`, byte-identical to DX11 | `66K`, `7281b053c6a571a0` |
| `imnodes_gl3.exe` (ImNodes + Dear ImGui 1.91.9) | C++ Win32 + OpenGL 3 / WGL (MIT) | `1280x800`, crisp 4-node graph, Bezier links, MiniMap matching DX11/DX12 | `3.0M`, `imnodes_gl3.png` |

## Regression Re-Verification (9 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `Notepad3.exe` (`D:/np3_sample.txt`) | PASS (visually verified: gutter `1-3` + all 3 document lines) | `3.3M`, `148123d9cbaded43` |
| `Notepad4.exe` | PASS (byte-identical to Wave 5-11) | `3.4M`, `b94c2cbe1416bb64` |
| `SciTE.exe` | PASS (byte-identical to Wave 3-11 after `WS_CHILD` fix) | `1.4M`, `c0bf2ab358131d31` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-11) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` | PASS (byte-identical to Wave 6-11, `rc=0`) | `42K`, `2ea67b924fdcb4f4` |
| `d3d12_cube.exe` | PASS (`rc=0`, checkered green/blue 3D cube verified visually) | `78K`, `863fd13757d7b825` |
| `implot_dx12.exe` | PASS (byte-identical to Wave 11, `rc=0`) | `90K`, `ec9b44c62e3bd1ea` |
| `cgltf-sapp_d3d11.exe` | PASS (`rc=0`, matches Wave 11 reference frame) | `20K`, `d8bb094226fd15c0` |
| `rfxgen.exe` | PASS (byte-identical to Wave 10-11) | `1.1M`, `78f3b2d26aabacef` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`828` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `80G` before, `80G` after (`876G` available, `9%` used)
