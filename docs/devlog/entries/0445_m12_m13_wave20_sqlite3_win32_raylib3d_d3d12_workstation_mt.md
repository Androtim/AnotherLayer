# Entry 0445: M12+M13 Wave 20 (SQLite3 + Win32 ComCtl32, Raylib 5.5 3D, D3D12 Multi-Library Workstation, and Multi-Threaded Zig 0.15.2)

Date: 2026-12-20
Branch: `entry445-m12-m13-wave20-raylib-3d-imgui-docking-d3d12-postfx-go-zig` (base `df55563`)

## Summary

Wave 20 exercises 4 distinct native Win64 software stacks on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg):

1. **Official SQLite3 3.55.0 (`sqlite3.c`, Public Domain) + Native Win32 ComCtl32 Desktop Database Browser** (`sqlite3_win32_browser.exe`): real on-disk database with foreign keys, savepoints, transactions, `FTS5`, `JSON1`, `WAL` shared-memory roundtrip, and Win32 VFS locking checks (`LockFileEx`/`UnlockFileEx`, `FlushFileBuffers`, `SetFilePointerEx`, `GetTempPathW`), displayed via `SysTreeView32`, report-mode `SysListView32`, multiline `EDIT`, and 3-part `msctls_statusbar32`.
2. **Unmodified Official Raylib 5.5 3D Examples** (`models_loading_gltf.exe`, `shaders_shadowmap.exe`, `core_3d_camera_split_screen.exe`): compiled from official Raylib 5.5 sources using Zig 0.15.2 `cc` (`x86_64-windows-gnu`) against OpenGL 4.5 (llvmpipe) on Wayland.
3. **Combined Native Win64 D3D12 Multi-Panel Workstation** (`d3d12_imgui_workstation.exe`): official **Dear ImGui 1.91.9 + ImPlot 0.16 + ImNodes + ImGuiColorTextEdit** running together in one `1280x760` D3D12 light-theme layout with dynamic vertex/index streaming and scissor clipping.
4. **Multi-Threaded Zig 0.15.2 Native Win64 Renderer** (`zig_mt_workstation.exe`): Go is not installed in WSL, so this uses pure Zig 0.15.2 with 4 `CreateThread` worker threads, `SRWLOCK`, `CONDITION_VARIABLE`, `WaitForMultipleObjects`, `VirtualAlloc` double-buffering, and `VirtualProtect` driving live raymarched spheres with soft shadows via `SetDIBitsToDevice` and GDI text.

Testing uncovered and fixed 4 real `al-hle` / `al-runtime` gaps:

1. `SysListView32` report-mode messages (`LVM_INSERTCOLUMNA/W`, `LVM_INSERTITEMA/W`, `LVM_SETITEMTEXTA/W`, `LVM_DELETEITEM`, `LVM_DELETEALLITEMS`, `LVM_DELETECOLUMN`, `LVM_GETITEMCOUNT`, `LVM_SETEXTENDEDLISTVIEWSTYLE`) were unhandled, leaving report tables blank.
2. `SysTreeView32` top-level windows did not query `TVM_INSERTITEMA/W` hierarchy items during `collect_toplevel_controls_recursive`, and `msctls_statusbar32` (`SB_SETTEXTW`) overwrote a single text string instead of tracking multi-part status sections (`SB_SETPARTS`, `SB_GETPARTS`, `SB_SETTEXTA/W`).
3. `paint_linux_toplevel_window` cleared the client area with `CLR_BTNFACE` before drawing child controls, overwriting custom parent `WM_PAINT` drawing (headers and badges) presented on the `BeginPaint` DC.
4. `al-run --capture <path>` only checked DXGI, WGL, and Direct2D captures and failed on pure GDI32 apps even after live `wl_shm` frames were presented.

Only `crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`, `crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`, and this devlog were edited. `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and PRs #89-#90 files (`winhttp_ext.rs`, `tls13.rs`, `websocket.rs`, `gui_apps_batch15.rs`, `symbol_table.rs`) were left untouched.

## Changes Landed

1. **GDI32 Last-Presented Capture & Guest Client-Area Background Preservation (`crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`, `crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Added `CapturedFrame` alias, `last_presented_frame()`, `record_hwnd_guest_frame()`, `last_hwnd_guest_frame()`, and `blit_xrgb_clipped_to_hdc()` on `GdiFramebufferStore`.
   - Recorded non-uniform guest `EndPaint` surfaces per `HWND` and passed them into `render_win32_toplevel_surface_with_bg()` so custom parent `WM_PAINT` graphics persist beneath native child controls.
   - Added a `GdiFramebufferStore::global().last_presented_frame()` fallback in `linux64_exec.rs` so `al-run --capture <path>` works uniformly across DXGI, OpenGL/WGL, Direct2D, and GDI32.
   - Added unit test `last_presented_frame_and_guest_bg_blit`.

2. **Real `SysListView32`, `SysTreeView32`, and Multi-Part `msctls_statusbar32` (`crates/al-runtime/src/linux64_exec.rs`, `crates/al-hle/src/win64_os_ext/gdi_raster.rs`)**
   - Added per-HWND state tracking (`linux_listview_states`, `linux_treeview_states`, `linux_statusbar_states`) with full cleanup in `LinuxDialogHooksGuard::drop`.
   - Added structured report-mode `ListView` rendering (column header bar, vertical column dividers, alternating row stripes, soft gridlines, clipped cells) and segmented multi-part `StatusBar` rendering (with safe `lo = (cur_x + 24).min(hi)` clamping so narrow trailing segments never panic).
   - Added indented hierarchy formatting (`format_treeview_lines`) for `SysTreeView32` in top-level Win32 windows.
   - Removed the duplicate unreachable `0x040B` arm and switched `SB_GETPARTS` to `.iter().enumerate().take(n)`.
   - Added unit test `listview_report_and_multipart_statusbar_render` covering narrow trailing statusbar parts.

## Wave 20 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Visual Notes |
| --- | --- | --- |
| `sqlite3_win32_browser.exe` | Official SQLite 3.55.0 (`sqlite3.c`, Public Domain) + native Win32 ComCtl32 (`960x580`) | `SQLITE3_VFS_CHECK`: `LockFileEx/UnlockFileEx: PASS`, `WAL SHM roundtrip: PASS`, `TempPath: PASS`, `fails=0`, `rows=36`, `fts_hits=2`, `json={"engine":"SQLite","ver":"3.55.0","projects":10,"fts_hits":2}`. Visually verified custom blue header + emerald badge, indented `SysTreeView32`, 6-column/10-row report-mode `SysListView32`, multiline `EDIT`, and 3-part `msctls_statusbar32`. (Stays open in `GetMessageW` until closed; captured cleanly with `AL_GDI_CAPTURE_PATH`.) |
| `models_loading_gltf.exe` | Unmodified official Raylib 5.5 `examples/models/models_loading_gltf.c` + `robot.glb` (`800x450`, OpenGL 4.5) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `non_black_px=360000`, `1080598B`, `sha256=10646c8cec91ebbb`. Visually verified animated `Robot_Dance` glTF model on 3D grid. |
| `shaders_shadowmap.exe` | Unmodified official Raylib 5.5 `examples/shaders/shaders_shadowmap.c` + GLSL 330 shadowmap (`800x450`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `non_black_px=360000`, `1080598B`, `sha256=5a390c9b7fce7395`. Visually verified crisp directional shadows from robot and cube onto cyan platform. |
| `core_3d_camera_split_screen.exe` | Unmodified official Raylib 5.5 `examples/core/core_3d_camera_split_screen.c` (`800x450`, dual RTT) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `non_black_px=360000`, `1080598B`, `sha256=cd31158122203971`. Visually verified crisp side-by-side Camera 1 ground and Camera 2 overhead 3D viewports. |
| `d3d12_imgui_workstation.exe` | Dear ImGui 1.91.9 + ImPlot 0.16 + ImNodes + ImGuiColorTextEdit in one D3D12 frame (`1280x760`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `presented=12`, `vtx=10319`, `idx=22014`, `scissor_cmds=19`, `non_black_px=970830`, `sha256=bd33aec7272eebf4`. Visually verified all 4 panes crisp with white ImNodes titles, shaded plots, bar histogram, HLSL syntax highlighting, and inspector table. |
| `zig_mt_workstation.exe` | Pure Zig 0.15.2 (`-target x86_64-windows-gnu`), 4 `CreateThread` workers, `SRWLOCK`, `CONDITION_VARIABLE`, `WaitForMultipleObjects`, `VirtualAlloc`, `VirtualProtect` (`960x560`) | `rc=0` (`ExitProcess`), `hle_errors=0`, `frames=12`, `tiles=48`, `wait_all_ok=12`, `srw_reads=52`, `vprotect=OK`. Captured directly via `al-run --capture` (`non_black_px=537600`, `sha256=3899d69b8d5e1337`). Visually verified matching `T0`-`T3` color bands/badges and soft-shadowed lit spheres. |

## Regression Re-Verification (8 Existing Live Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (improved) | Initial run caught a `.clamp(min > max)` panic in the new multi-part `StatusBar` renderer on a narrow trailing segment; fixed and re-verified clean (`3373583B`, `sha256=1039bcb503800e46`). Now renders all 12 real `Notepad3` statusbar panels live (`Ln 1 / 4 | Col 1 / 32 | ... | 123 bytes | Unicode (UTF-8) Signature | LF* | INS | STI`). |
| `7zFM.exe` | PASS (improved) | `2971723B`, `sha256=05d5dab4f4e60e7a`. Now renders its real multi-part `msctls_statusbar32` (`0 / 4 object(s) selected` plus trailing segments). (Virtual `LVS_OWNERDATA` list rows remain a follow-up item.) |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `47080B`, `sha256=663ba0ddcb921fc5` (identical to Wave 19). |
| `nuklear_gdi.exe` | PASS | `1440773B`, `sha256=132e864593a426a1` (identical to Wave 19). |
| `libui_drawtext.exe` | PASS | `989033B`, `sha256=902bce8fc9b2d50e` (identical to Wave 19). |
| `d2d_dwrite_showcase.exe` | PASS | `1844048B`, `sha256=c65b17b5bdd11500` (identical to Wave 19). |
| `d3d12_cgltf_skinning.exe` | PASS | `213779B`, `sha256=461f010c60606995` (identical to Wave 19). |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`851` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `83G` used, `874G` available (`9%` used)
