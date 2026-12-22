# Entry 0562: M12 Win32 Menu Bar Rendering and Direct2D-to-GDI Window Composition

- **Date:** 2026-12-22
- **Phase / Milestone:** Phase 2 / M12 (Native Win32 Desktop App Compatibility)
- **Branch:** `entry562-m12-win32-menubar-and-d2d-gdi-composition`
- **External crates added:** 0

## What Was Fixed

Entry 0561 visually checked both capture paths of `win32_d2d_dwrite_studio.exe` and found two desktop window composition gaps:

1. **Programmatic Win32 menu bars were not rendered.** Menus loaded from `RT_MENU` resources worked, but menus built at runtime with `CreateMenu`, `CreatePopupMenu`, `AppendMenuW`, `AppendMenuA`, or `InsertMenuItemW` and attached with `SetMenu` never showed up in the window chrome.
   - `paint_linux_toplevel_window` only checked `sdl3_raylib_wgpu.get_window_menu(hwnd)` (missing `gui_apps_ext.window_menu(hwnd)`, where `SetMenu` stores the handle) and only read `human_cpp_batch1::lookup_loaded_menu` (missing `godot_user32_final_a_m`, where runtime menu items are stored).
   - `hle_append_menu_a` was a no-op stub returning `1` instead of recording string items in `godot_user32_final_a_m`.
2. **Direct2D `ID2D1HwndRenderTarget` frames did not composite into the GDI window framebuffer.** Mixed Direct2D/DirectWrite + Win32 chrome apps showed split output: `AL_GDI_CAPTURE_PATH` had the titlebar and StatusBar over a blank client area, while `--capture` had only the raw Direct2D canvas with no window frame, menu bar, or StatusBar.

## Changes

- **`crates/al-hle/src/win64_os_ext/godot_user32_final_a_m.rs`:** Added `has_menu` and `menu_item_texts` helpers to query live runtime menu handles and return non-empty, non-separator item labels.
- **`crates/al-hle/src/win64_os_ext/human_cpp_batch1.rs`:** Updated `hle_append_menu_a` to forward string/popup/separator appends on tracked menu handles to `godot_user32_final_a_m.insert_menu_item_w` (keeping fallback return `1` for untracked handles).
- **`crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs`:** Added `HwndClientLayout` plus `record_hwnd_client_layout`, `clear_hwnd_client_layout`, `hwnd_client_layout`, and `composite_hwnd_client_frame`. This clips external client-area frames (like Direct2D) inside the window frame, below the titlebar and menu bar, and above any reserved bottom strip such as a `StatusBar`.
- **`crates/al-hle/src/d2d1_com.rs`:** Updated `publish_hwnd_frame` to composite top-level `ID2D1HwndRenderTarget` frames into the HWND's `GdiFramebufferStore` client area (and present the unified window via `present_and_capture_hdc`) when a layout is registered, falling back to raw `present_gdi_xrgb` only when no composed GDI layout exists. `last_hwnd_frame()` remains unchanged.
- **`crates/al-runtime/src/linux64_exec.rs`:**
  - Resolved `HMENU` from both `gui_apps_ext.window_menu` and `sdl3_raylib_wgpu.get_window_menu`, falling back from `lookup_loaded_menu` to `godot_user32_final_a_m.menu_item_texts`.
  - Allowed `paint_linux_toplevel_window` to re-composite windows that actively render via a top-level Direct2D `ID2D1HwndRenderTarget`, passing the Direct2D XRGB frame as the client background beneath child controls (`StatusBar`), and recorded the `HwndClientLayout` (including bottom `StatusBar` reservation).
  - Cleared `HwndClientLayout` on window destruction.
  - Updated the `--capture` fallback order to prefer `GdiFramebufferStore::last_presented_frame()` over raw `d2d1_com::last_hwnd_frame()` so unified windows are captured identically on both paths while pure headless Direct2D apps still fall back to `last_hwnd_frame()`.

## Tests Added

Both new unit tests hold `crate::win64_os_ext::lock_global_os_ext_for_test()` and are headless-CI safe:

- `d2d1_com::tests::publish_hwnd_frame_composites_client_area_preserving_chrome_and_statusbar`: Verifies `publish_hwnd_frame` composites into the client area without overwriting the titlebar, menu bar, or bottom reserved `StatusBar` rows, while keeping `last_hwnd_frame()` populated.
- `win64_os_ext::gdi_raster::tests::toplevel_menu_bar_renders_labels_and_skips_when_empty`: Verifies runtime menu creation (`create_popup_menu` + `insert_menu_item_w`) renders glyph pixels in the menu strip when attached and omits the menu strip when empty.

## Verification

- **Visual inspection (`read_file` on PNGs under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w58/entry562`):**
  - `win32_d2d_dwrite_studio.exe`: Unified desktop window showing titlebar, `File  View  Help` menu bar with underlined mnemonics and divider line, Direct2D linear/radial gradients and vector shapes, DirectWrite typography, color swatches, and bottom `StatusBar`. Both `AL_GDI_CAPTURE_PATH` and `--capture` produce the identical PNG (`sha256=d5a5fdf26311d052`).
  - `7zFM`, `Notepad3`, `comctl32_inspector`, and `sqlite3_win32_browser`: Verified visually with crisp menu bars, toolbars, controls, and status bars and zero layout regressions.
- **WSL checks (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):**
  - `cargo fmt --all -- --check`: pass.
  - `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: pass (0 warnings).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed`.
  - `cargo test -p al-hle --lib -q`: `1035 passed; 0 failed; 1 ignored` in 11.16s (parallel).
- **10 standard desktop and audio regressions:**
  - Captured and visually inspected: `7zFM` (`a33a16ffb6d066dc`), `Notepad3` (`1039bcb503800e46`), `comctl32_inspector` (`afacc6e5f831f0f8`), `sqlite3_win32_browser` (`b1f17f4868905aec`). (Interactive Win32 apps hit their expected `timeout` exit `124` after painting.)
  - Passed (`exit_code=0`, `hle_errors=0`): `CactusViewer` (`1dd7182b09092002`), `d3d12_imgui_workstation` (`df4839aa9cb1db58`), `d3d12_mesh_shader_scene` (`4ec3ecd37ed86011`), `d3d12_dxr_pipeline_scene` (`3556f49e175bcc01`), `zig_mt_workstation` (`fd8632e0716656ce`), `audio_decoders_probe` (`xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`).
- **Windows `xtask` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo run -p xtask -- policy`: pass (1137 files scanned).
  - `cargo run -p xtask -- devlog-check`: pass (48 files validated).
