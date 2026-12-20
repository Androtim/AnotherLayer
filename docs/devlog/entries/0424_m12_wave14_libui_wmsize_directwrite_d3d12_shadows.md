# Entry 0424: M12 Wave 14 (libui-ng WM_WINDOWPOSCHANGED/Subclass Relayout + DirectWrite drawtext, D3D12 Shadow Mapping & 2-MRT Deferred, Raygui, and SDL3)

Date: 2026-12-20
Branch: `entry424-m12-wave14-libui-wmsize-directwrite-d3d12-shadows-sdl3gpu` (base `b2e07d4`)

## Summary

Wave 14 closes the Entry #420 `libui_controlgallery.exe` layout follow-up with general Win32 layout, text-query, coordinate-chain, and subclass fixes, verifies official `libui-ng` `drawtext` (Direct2D + DirectWrite formatted typography) and `datetime`, validates two new native Win64 **D3D12** multi-pass 3D scenes (**2-pass PCF directional shadow mapping** and **multi-texture + 2-MRT G-buffer deferred lighting**), verifies official **Raygui 4.0** on cached Raylib 5.5 and additional official **SDL3 3.2.30** demos (`07_streaming_textures`, `08_rotating_textures`, `02-woodeneye-008`, `gpu`), and re-verifies 10 existing live Wayland apps.

Only files under `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were edited. Zero external crates were added, and `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, and `Cargo.lock` were untouched.

## Root Causes and General Fixes Landed

1. **Synchronous `WM_WINDOWPOSCHANGED` and `DefWindowProcW` move/size dispatch (`crates/al-runtime/src/linux64_exec.rs`)**
   - `hle_set_window_pos` previously recorded geometry updates without sending `WM_WINDOWPOSCHANGED` (`0x0047`), so Win32 containers and dialogs that relayout in `WM_WINDOWPOSCHANGED` (`libui-ng` `uiWindow`, `uiContainerClass`, `#32770` tab pages, `uiGroup`) never resized their children.
   - `hle_set_window_pos` now syncs child geometry inside `linux_child_windows`, preserves the `cx > 0 && cy > 0` guard for host swapchain updates, and sends `WM_WINDOWPOSCHANGED` synchronously with a Win64 `WINDOWPOS` struct and a thread-local recursion cap (`< 16`).
   - `hle_def_window_proc_w` now translates `WM_WINDOWPOSCHANGED` into `WM_MOVE` (`0x0003`) and `WM_SIZE` (`0x0005`) when `SWP_NOMOVE`/`SWP_NOSIZE` are clear.

2. **Cumulative screen-space origins for child windows (`crates/al-hle/src/win64_os_ext/godot_batch3.rs`, `engine_ui_sys.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - `GetWindowRect`, `ClientToScreen`, `ScreenToClient`, and `MapWindowPoints` previously read parent-relative coordinates directly, causing sibling mapping (`MapWindowPoints(NULL, parent, &r)`) to shift child tab pages by `(-14, -14)` when parents had non-zero offsets.
   - Added `set_screen_origin_hook` / `window_screen_origin` backed by `linux_screen_origin`, walking `linux_child_windows` parent links (cycle-safe, max depth 16) while keeping parent-relative `window_rect_for` unchanged for recursive control painting.

3. **`WM_GETTEXTLENGTH` / `WM_GETTEXT`, `comctl32!SetWindowSubclass` dispatch, and `DTM_*` (`crates/al-hle/src/win64_os_ext/comctl_comdlg_imm_ext.rs`, `gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Added `WM_GETTEXT` (`0x000D`) and `WM_GETTEXTLENGTH` (`0x000E`) in `send_message_impl`, fixing zero-width text measurements for `Button`, `Checkbox`, `Label`, `uiForm` labels, and multi-line label height clipping across all `libui-ng` apps.
   - Added `has_subclass` / `in_subclass_dispatch` on `ComctlComdlgImmState` and wired `def_subclass_proc` dispatch into `send_message_impl` and `hle_set_window_pos` so subclassed controls (such as `libui-ng` `uiGroup` / `groupSubProc`) receive layout messages.
   - Added `DTM_GETSYSTEMTIME`, `DTM_SETSYSTEMTIME`, `DTM_SETFORMATA`, and `DTM_SETFORMATW`, mapped `SysDateTimePick32` to `DialogControlKind::ComboBox`, and provided default date/time text when unset.
   - Extended `TabControl` painting in `gdi_raster.rs` to render `\x1f`-delimited tab labels (`Basic Controls`, `Numbers and Lists`, `Data Choosers`) with active/inactive styling while preserving existing single-tab fallback behavior.

4. **Unit tests added (pure Rust, Windows and Linux safe)**
   - `comctl_comdlg_imm_ext`: `has_subclass_tracks_registration_and_removal`.
   - `gdi_raster`: `datetime_picker_and_multi_tab_strip_render`.

## Wave 14 Apps Verified Live on Linux Wayland (All Inspected via `read_file`)

| App | Stack / License | Result & Capture Notes |
| --- | --- | --- |
| `libui_controlgallery.exe` | Official libui-ng (MIT), Comctl32 + `#32770` + `SetWindowSubclass` | `646x510`, continuous GUI loop; crisp `Basic Controls / Numbers and Lists / Data Choosers` tab bar, `Button` + `Checkbox` side-by-side, full 2-line label, separator, and full-width `Entries` GroupBox with all 5 expanded rows (`Entry`, `Password Entry`, `Search Entry`, `Multiline Entry`, `Multiline Entry No Wrap`). |
| `libui_drawtext.exe` | Official libui-ng (MIT), Direct2D + DirectWrite | `646x510`, continuous GUI loop; clean `DejaVu Sans Book 10` button, `Alignment` label + dropdown, `System Font` label + checkbox, and right-side DirectWrite formatted `uiAttributedString` column (varying size, bold weight, wrapping, ligatures). |
| `libui_datetime.exe` | Official libui-ng (MIT), `SysDateTimePick32` | `326x270`, continuous GUI loop; crisp `2026-12-20` date pickers, `12:00:00` time picker, and `Now` / `Unix epoch` buttons. |
| `d3d12_shadowmap.exe` | Native Win64 C++ D3D12 + `d3dcompiler_47.dll` | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `800x600`, `presented=6`, `wall=274.97ms`, `sha256=10001f8b96cc30c9`; 2-pass `1024x1024` `D32_FLOAT` shadow map with slope-scaled bias and 3x3 `SampleCmpLevelZero` PCF soft shadows across checkered ground and 4 lit blocks. |
| `d3d12_multi_tex_mrt.exe` | Native Win64 C++ D3D12 + `d3dcompiler_47.dll` | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `800x600`, `presented=6`, `wall=241.67ms`, `sha256=e9f03c9d3b448a58`; dual procedural textures rendered to 2-MRT G-buffer (`R8G8B8A8_UNORM` albedo + `R16G16B16A16_FLOAT` world normal) and composed via deferred lighting full-screen pass. |
| `raygui_controls_test_suite.exe` | Official Raygui 4.0 + Raylib 5.5 + OpenGL 4.5 (zlib) | Continuous GUI loop; crisp full controls suite (dropdowns, checkbox, spinner, text boxes, button states, list views, HSV color picker + alpha checkerboard, toggle group, progress bar, scroll panel, grid, status bar). |
| `sdl3_07_streaming_textures.exe` (D3D12) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, `presented=12`, crisp streaming green bar texture (`ae16b0128c7f8b62`). |
| `sdl3_08_rotating_textures.exe` (D3D12) | Official SDL3 3.2.30 example (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, `presented=12`, crisp tilted stone-textured SDL logo. |
| `sdl3_woodeneye_008.exe` (D3D12) | Official SDL3 3.2.30 3D demo (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `640x480`, `presented=12`, crisp 3D wireframe floor grid and crosshair (`f5baf71000dfd291`). |
| `sdl3_drv_test.exe gpu` | C SDL3 3.2.30 + `SDL_GPU` D3D12 (zlib) | `rc=0`, `hle_errors=0`, `live_com_leaked=8`, `640x480`, `presented=12`, crisp frame 11 matching Wave 13 (`18478f9fdb42c6fb`). |

Note: `sdl3_audio_01.exe` reported `DirectSound: failed to load DSOUND.DLL` even with `SDL_AUDIO_DRIVER=dummy` because the Windows SDL3 build selects DirectSound directly; tracked as a future audio backend item.

## Regression Re-Verification (10 Existing Live Wayland Apps)

| App | Status | Size & SHA-256 |
| --- | --- | --- |
| `Notepad3.exe` (`np3_sample.txt`) | PASS (visually verified: title bar, gutter `1-3`, all 3 lines) | `3.3M`, `148123d9cbaded43` |
| `nuklear_gdi.exe` | PASS (byte-identical to Wave 12-13) | `1.4M`, `132e864593a426a1` |
| `libui_histogram.exe` | PASS (visually verified: all 10 spinboxes expanded cleanly beside Direct2D histogram) | `966K`, `be020186d355f9ed` |
| `Notepad4.exe` | PASS (byte-identical to Wave 5-13) | `3.4M`, `b94c2cbe1416bb64` |
| `SciTE.exe` | PASS (visually verified: 2px taller tab strip, crisp layout) | `1.4M`, `2e126e34e0fabc1f` |
| `7zFM.exe` | PASS (byte-identical to Wave 5-13) | `2.9M`, `af8b7128194eb0fc` |
| `CactusViewer.exe` (`--max-frames 3`) | PASS (`rc=0`, byte-identical to Wave 6-13, visually verified) | `2ea67b924fdcb4f4` |
| `d3d12_msaa_mip_bundle.exe` | PASS (`rc=0`, byte-identical to Wave 13) | `270K`, `f8bfe4b0f98f4b29` |
| `imguizmo_dx12.exe` (`--max-frames 8`) | PASS (`rc=0`, visually verified: grid, gizmos, `ViewManipulate` cube) | `2f84ed5480c64fab` |
| `cgltf-sapp_d3d11.exe` | PASS (`rc=0`, byte-identical to Wave 11-13) | `19K`, `d8bb094226fd15c0` |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`0` warnings, `0` errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle`: PASS (`831` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- WSL disk usage (`df -h /`): `81G` before, `81G` after (`876G` available, `9%` used; `w14` cache trimmed to `40M`)
