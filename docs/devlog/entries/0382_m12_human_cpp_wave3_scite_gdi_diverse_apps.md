# Entry 0382: M12 Human-Written C/C++/Go/Zig Wave 3 (SciTE, PuTTY, rfxgen, Raygui, micro, sokol-shdc)

Date: 2026-12-20
Branch: `entry382-m12-human-cpp-wave3-scite-sokol-imgui-go-zig` (base `325d924`)

## Summary

Resumed Wave 3 compatibility work on established, human-written, permissive-license Windows C, C++, Go, and Zig software running natively on Linux x86_64 via `al-run` and WSLg Wayland. Zero external crates were added and only `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were modified.

## Root Causes Fixed

1. **`WindowManager::destroy_window` prematurely queued `WM_QUIT` (`crates/al-hle/src/window.rs`)**
   - `SciTE.exe` creates a temporary `WS_CHILD` `ComboBox` (`0x1000d`, title `"Aby"`) to measure control metrics and immediately destroys it before entering the main paint loop.
   - `destroy_window` previously pushed a synthetic `WM_QUIT` unconditionally, causing SciTE to exit with code 0 after 58 messages and before painting its main window (`0x10001`).
   - Updated `destroy_window` to queue synthetic `WM_QUIT` only when destroying a non-child window with no other live visible top-level window.

2. **WASAPI `IPropertyStore::GetValue` returned empty `VT_EMPTY` for device format keys (`crates/al-hle/src/audio_wasapi.rs`)**
   - `rfxgen.exe` v5.0 (Raylib/miniaudio) queried `PKEY_AudioEngine_DeviceFormat` (`{F19F064D-082C-4E27-BC73-6882A1BB8E4C}`, pid `0`). Receiving `S_OK` with a zeroed `PROPVARIANT` caused miniaudio to pass a null format pointer into `IAudioClient::IsFormatSupported` and fault reading `nChannels` at `0x2`.
   - Extracted shared `alloc_default_mix_format()` returning a 40-byte 48 kHz stereo `WAVEFORMATEXTENSIBLE` (`IEEE_FLOAT`) allocated via `CoTaskMemAlloc`, and returned it as `VT_BLOB` (65) for `PKEY_AudioEngine_DeviceFormat` (pid `0`) and `PKEY_AudioEngine_OEMFormat` (pid `3`).

3. **Top-level GDI32 control clipping, chrome inset, and status bar honesty (`crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Fixed missing `GodotBatch3State::window_pos` call in `collect_toplevel_controls_recursive` by switching to the existing `window_rect_for(c.hwnd)`.
   - Clipped every child control in `render_win32_toplevel_surface` to the client rect `[0, 0, cw, ch]` and skipped collapsed (`<= 2px`) controls so SciTE's secondary `Scintilla` pane (`Run`, positioned at `x=576`) no longer overflows into a black right gutter.
   - Inset `Editor` panes cleanly beneath overlapping top-edge `Toolbar`/`TabControl` strips and above bottom-edge `StatusBar` strips so SciTE's `Tab` strip no longer covers line `1`.
   - Removed the hardcoded `"Ln 1, Col 1  UTF-8"` placeholder from the right `StatusBar` pane.
   - Prior first-half Wave 3 changes already in place on this branch: baseline-aligned `glyph_5x9` bitmap font with true descenders and refined radio bevels, `Toolbar`/`StatusBar`/`Editor` classification, `render_win32_toplevel_surface`, `GetClassInfoW` delegating to `GetClassInfoExW`, `load_menu_from_rsrc`, stateful `BeginDeferWindowPos`/`DeferWindowPos`/`EndDeferWindowPos` wired via `set_defer_window_pos_hook`, Common Controls class atoms and `builtin_default_control_wndproc` (`WM_NCCREATE=1`), `WS_CHILD` empty default title fix, `RT_MENU` class menu attachment, `GWLP_WNDPROC` table sync, and `paint_linux_toplevel_window`.

## Live Wayland Verification & Visual Captures

All listed PNG captures were visually inspected via `read_file`. Dimensions and SHA-256 prefixes were computed from the captured files:

| App | Version / Stack | License | Path / Status | Capture | Dims & Hash |
| --- | --- | --- | --- | --- | --- |
| `SciTE.exe` | 5.5.2 (C++ Win32 + `Scintilla.dll` + `Lexilla.dll`) | Scintilla/SciTE Permissive (HPND) | PASS (live Wayland GDI, 9 decoded `RT_MENU` items, clean clipping & tab inset) | `scite_w3b.png` | `582x790`, 1,380,303 B, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | MIT | PASS (live Wayland GDI, crisp `glyph_5x9` descenders & radio buttons) | `putty_w3b.png` | `531x540`, 860,893 B, `5d26e9fc902f8868` |
| `puttygen.exe` | 0.85 (C Win32) | MIT | PASS (live Wayland GDI, crisp alignment & text) | `puttygen_w3.png` | `706x548`, 1,161,365 B, `913324d6b694ffe7` |
| `pterm.exe` | 0.85 (C Win32) | MIT | PASS (live Wayland GDI, About dialog renders; edit box body remains empty) | `pterm_w3.png` | `480x272`, 392,045 B, `91bed60735cada4e` |
| `rfxgen.exe` | v5.0 (C Raylib/Raygui + miniaudio WASAPI) | zlib | PASS (FIXED: live Wayland WGL Genesis UI, zero crash) | `rfxgen_w3b.wgl.png` | `642x605`, 1,165,988 B, `b49d19ed002eb754` |
| `rguilayout.exe` | v4.0 (C Raylib/Raygui) | zlib | PASS (live Wayland WGL) | `rguilayout_w3.wgl.png` | `1296x839`, 3,263,184 B, `3066333877785442` |
| `rguistyler.exe` | v6.0 (C Raylib/Raygui) | zlib | PASS (live Wayland WGL) | `rguistyler_w3.wgl.png` | `1828x899`, 4,931,458 B, `92261bc01f7a3979` |
| `micro.exe` | 2.0.15 (`6a62575b`, Go CLI editor) | MIT | PASS (`--version`, `exit_code=0`, 11,997 SEH entries, 45,986 relocs, `wx_violations=0`) | CLI | n/a |
| `sokol-shdc.exe` | C/C++ Sokol shader compiler | zlib | PASS (`--help`, `exit_code=0`, 13,281 SEH entries, 25,172 relocs, `wx_violations=0`) | CLI | n/a |
| `lite-xl.exe` | 2.1.8 (C/Lua SDL2) | MIT | Regression PASS (live Wayland GDI) | `lite-xl_w3.png` | `1552x903`, 4,205,659 B, `440944df756a512d` |
| `tracy-profiler.exe` | 0.15.1 (C++ Dear ImGui/GLFW/GL) | BSD-3-Clause | Regression PASS (live Wayland WGL) | `tracy_w3.wgl.png` | `1650x960`, 4,753,388 B, `2f7d42ab4d4a0099` |
| `SHADERed.exe` | C++ OpenGL/SDL2/Dear ImGui | MIT | Regression PASS (live Wayland WGL) | `shadered_w3.wgl.png` | `800x600`, 1,440,773 B, `a2191c0f0aeb66de` |
| `tic80.exe` | 1.4.1 (`b3dbd59`, C/D3D11 to Vulkan) | MIT | Regression PASS (31 Wayland swapchain frames, `exit_code=0`, boot pattern) | `tic80_w3b.png` | `1024x576`, 34,385 B, `8be885fe8fa0dc35` |

### Remaining Documented Blockers (Out of Scope for Entry 0382)

- `Notepad3.exe` 7.26.602.1 (BSD-3-Clause): 42 unresolved PE64 imports across 8 DLLs (`COMCTL32`, `SHLWAPI`, `SHELL32`, `USER32`, `GDI32`, `KERNEL32`, `ADVAPI32`, `api-ms-win-core-path-l1-1-0.dll`).
- `Notepad4.exe` v26.12r6496 (BSD-3-Clause): 53 unresolved PE64 imports across 8 DLLs (`UxTheme` buffered paint/animation, `SHLWAPI`, `COMCTL32`, `SHELL32`, `USER32`, `GDI32`, `KERNEL32`, `ADVAPI32`).
- `zls.exe` (Zig LSP, MIT): exits with code 3 (`aborting due to recursive panic`) after 6 `ntdll.dll` calls during Zig runtime startup.
- `CactusViewer.exe`: stayed alive in timeout loop (`RC=124`), did not emit a DXGI capture within the 8-second window.

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS (`FMT_RC=0`)
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`CLIPPY_RC=0`)
- `cargo test -p al-hle pre_emit_hle_catalog_has_no_duplicates`: PASS (`CAT_RC=0`)
- `cargo test -p al-runtime`: PASS (`RT_RC=0`, 199 unit tests + 25 integration tests passed, 0 failed, 2 ignored)
- `cargo test -p al-hle`: 815 passed, 1 ignored, 1 failed (`gui_apps_batch7.rs:1301`, known pre-`f7ad6fc` expectation `[0, 0]` vs live `LineTo` pen `[10, 20]`)
