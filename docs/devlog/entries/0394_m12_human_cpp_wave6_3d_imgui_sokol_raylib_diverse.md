# Entry 0394: M12 Human-Written C/C++/Go/Zig Wave 6 (CactusViewer, Dear ImGui, Sokol, Raygui, LOVE, Go CLIs)

Date: 2026-12-20
Branch: `entry394-m12-human-cpp-wave6-3d-imgui-sokol-raylib-diverse` (base `b7cb892`)

## Summary

Wave 6 compatibility pass targeting established, human-written, permissive-license Windows C, C++, Go, and Zig graphics, 3D, and desktop software running natively on Linux x86_64 via `al-run` and WSLg Wayland (strictly CPU-only). Zero external crates were added and only `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were modified.

Unmodified official **Dear ImGui v1.91.9** (MIT, C++) Win32 examples (`DX11`, `DX12`, `OpenGL3`) and unmodified official **Sokol** (zlib, C) Win32 samples (`clear-sapp` and 3D rotating `cube-sapp` for both `D3D11` and `GLCore33`, with `cube-sapp.glsl.h` compiled by `sokol-shdc.exe` running on AnotherLayer itself) were cross-compiled using portable `zig 0.15.2` (`x86_64-windows-gnu`).

## Root Causes Fixed

1. **`CactusViewer.exe` timeout in `MsgWaitForMultipleObjects` (`crates/al-hle/src/win64_os_ext/engine_ui_sys.rs`, `crates/al-hle/src/win64_os_ext/godot_user32_final_a_m.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - `CactusViewer.exe` v2.3.0 (C++ D3D11) renders 4 frames during startup and then calls `MsgWaitForMultipleObjects(1, &[hEvent], FALSE, INFINITE, QS_ALLINPUT)` waiting for input or close events.
   - Three real Win32 gaps caused it to block indefinitely:
     - When `n_count > 0`, `f_wait_all == 0`, and `dw_wake_mask != 0`, `hle_msg_wait_for_multiple_objects` only polled `poll_due_timers_and_messages()` once at entry and then waited inside `wait_for_multiple_objects(..., INFINITE)` forever. Updated it to wait in bounded 16ms slices and re-poll timers, paint state, and host events on each slice.
     - `poll_due_timers_and_messages()` only checked `window_state(fg).pending_messages`, missing windows in `dirty_paint_hwnds`. Added `is_dirty_paint_via_hook` and `any_dirty_paint_via_hook` in `godot_user32_final_a_m.rs`.
     - `post_wm_close_to_hwnd` on Linux (`al_rhi::post_close_to_linux_virtual_hwnd`) queues `CloseRequested` in the virtual HWND bridge, which was only drained by `pump_virtual_hwnd_events` inside `PeekMessage`/`GetMessage`/`ShowWindow`. Added `attach_pump_host_events_hook` (detached in `detach_runtime_hooks`) so `MsgWaitForMultipleObjects` pumps virtual HWND events and wakes immediately on Wayland close, resize, input, and `--max-frames` close requests.
   - `CactusViewer.exe --max-frames 3` and `--max-frames 4` now exit cleanly (`RC=0`, `202-323ms`, `presented=4`, `700x800`, `sha256=2ea67b924fdcb4f4`).

2. **Legacy HLSL `sampler` keyword broke official Dear ImGui DX11 (`crates/al-hle/src/d3dcompiler.rs`)**
   - `imgui_win32_dx11.exe` compiled its vertex shader (`vs_4_0`) cleanly, then failed `D3DCompile` on `imgui_impl_dx11.cpp`'s pixel shader (`ps_4_0`) with `error X3000: unknown type 'sampler'`. Because `ImGui_ImplDX11_CreateDeviceObjects()` returned early without creating the font atlas, `ImGui::NewFrame()` null-dereferenced at `imgui_win32_dx11.exe+0x10491`.
   - Added a token-aware preprocessor `normalize_legacy_hlsl_sampler_keyword` in `d3dcompiler.rs` (skipping comments, string/char literals, member accesses, and `sampler1D`/`2D`/`3D`/`CUBE`) that rewrites standalone declaration `sampler <ident>` to `SamplerState <ident>`, with unit test coverage. (Follow-up note for `crates/al-shader`: accept legacy HLSL `sampler` natively in the parser.)
   - `imgui_win32_dx11.exe` now renders all 12 frames live on Wayland (`RC=0`, `live_com_leaked=0`, `383.00ms`, `62.6 FPS`).

3. **Missing `USER32.dll!GetCursor` blocked all Sokol C samples (`crates/al-hle/src/win64_os_ext/godot_batch3.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - All four Sokol C samples (`sokol_clear_d3d11`, `sokol_cube_d3d11`, `sokol_clear_gl`, `sokol_cube_gl`) failed import resolution solely on `USER32.dll!GetCursor`.
   - Added `get_cursor` / `hle_get_cursor` backed by the existing `current_cursor: AtomicUsize` updated by `SetCursor`, and registered it in `PRE_EMIT_HLE_CATALOG`.

4. **Missing `dbghelp` and `MSVCP140` exports blocked `tracy-update.exe` (`crates/al-hle/src/win64_os_ext/godot_batch2.rs`, `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Implemented `dbghelp.dll!SymLoadModuleEx` (delegating to `hle_sym_load_module_64`), `dbghelp.dll!SymUnloadModule64` (removing the tracked module and returning `TRUE`), and `msvcp140.dll!?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAPEAD0PEAH001@Z` (setting all six MSVC x64 indirect buffer pointers at `+0x18`, `+0x20`, `+0x38`, `+0x40`, `+0x50`, `+0x58`).
   - `tracy-update.exe` 0.15.1 now resolves all imports and prints its full usage text in `19.06ms` (`exit_code=1` on `--help`).

## Live Wayland Verification & Visual Captures

All listed PNG captures were visually inspected via `read_file`. Dimensions, byte sizes, and SHA-256 prefixes were computed directly from the captured files:

| App | Version / Stack | License | Status | Capture | Dims & Hash |
| --- | --- | --- | --- | --- | --- |
| `CactusViewer.exe` | v2.3.0 (C++ Win32 + D3D11) | BSD-2-Clause | PASS (fixed `MsgWaitForMultipleObjects` + virtual HWND event pump; `--max-frames 4`, `RC=0`, pixel-art cactus mascot on dark checkerboard) | `cactus_w6_f4.png` | `700x800`, 42,721 B, `2ea67b924fdcb4f4` |
| `rguiicons.exe` | v4.0 (C Raylib/Raygui) | zlib | PASS (live Wayland WGL Genesis UI, 512 icon slots, 16x16 editor grid, zoom slider, hex boxes) | `rguiicons_w6.wgl.png` | `946x485`, 1,377,088 B, `d7225400edae4617` |
| `riconpacker.exe` | v3.0 (C Raylib/Raygui) | zlib | PASS (live Wayland WGL light UI, size buckets `256x256`..`16x16`, nested pack frames) | `riconpacker_w6.wgl.png` | `402x405`, 488,938 B, `796186948ae94b49` |
| `love.exe` | 11.5 (C++ SDL2 + OpenGL) | zlib | PASS (live Wayland WGL default idle screen with crisp clouds and yellow balloon duck mascot) | `love_w6.wgl.png` | `816x639`, 1,565,094 B, `f308cfdf9d7edd6f` |
| `imgui_win32_dx11.exe` | Dear ImGui v1.91.9 (C++ Win32 + D3D11) | MIT | PASS (fixed HLSL `sampler`; `RC=0`, `live_com_leaked=0`, `15.975 ms/frame` / `62.6 FPS`, Demo window & controls crisp) | `imgui_dx11_w6.png` | `1280x800`, 55,735 B, `a1037d1111d629f8` |
| `imgui_win32_dx12.exe` | Dear ImGui v1.91.9 (C++ Win32 + D3D12) | MIT | PASS (`RC=0`, `17.771 ms/frame` / `56.3 FPS`, Demo window & controls crisp) | `imgui_dx12_w6.png` | `1280x800`, 55,673 B, `1f4d53cbe8645cf5` |
| `imgui_win32_gl3.exe` | Dear ImGui v1.91.9 (C++ Win32 + OpenGL3) | MIT | PASS (live Wayland WGL, `10.875 ms/frame` / `92.0 FPS`, Demo window & controls crisp) | `imgui_gl3_w6.wgl.png` | `1280x800`, 3,073,098 B, `015224f0e85a2022` |
| `sokol_clear_d3d11.exe` | Sokol master `clear-sapp.c` (C Win32 + D3D11) | zlib | PASS (fixed `GetCursor`; `RC=0`, `live_com_leaked=0`, 11 presents, animated red clear) | `sokol_clear_d3d11_w6.png` | `400x300`, 5,208 B, `41ca9cfd9565d473` |
| `sokol_cube_d3d11.exe` | Sokol master `cube-sapp.c` (C Win32 + D3D11) | zlib | PASS (fixed `GetCursor`; shader compiled by `sokol-shdc.exe` on AnotherLayer; `RC=0`, `live_com_leaked=0`, crisp rotating 3D cube) | `sokol_cube_d3d11_w6.png` | `800x600`, 24,356 B, `f77434c2a3e39c4f` |
| `sokol_clear_gl.exe` | Sokol master `clear-sapp.c` (C Win32 + GLCore33) | zlib | PASS (fixed `GetCursor`; live Wayland WGL, animated red clear) | `sokol_clear_gl_w6.wgl.png` | `400x300`, 360,393 B, `8ef0991e62f50ab6` |
| `sokol_cube_gl.exe` | Sokol master `cube-sapp.c` (C Win32 + GLCore33) | zlib | PASS (fixed `GetCursor`; live Wayland WGL, crisp rotating 3D cube) | `sokol_cube_gl_w6.wgl.png` | `800x600`, 1,440,773 B, `d5d8235568174f0b` |
| `sokol-shdc.exe` | Sokol shader compiler (C/C++) | zlib | PASS (dogfooded compiling `cube-sapp.glsl` -> `cube-sapp.glsl.h`, 14,587 B, `RC=0`, 236.12ms) | CLI | n/a |
| `lazygit.exe` | 0.68.0 (Go CLI) | MIT | PASS (`--version`, `RC=0`, 101,756 relocs, 20,600 SEH entries, 66.13ms) | CLI | n/a |
| `gh.exe` | 2.108.0 (Go CLI) | MIT | PASS (`--version`, `RC=0`, 184,114 relocs, 33,272 SEH entries, 104.08ms) | CLI | n/a |
| `7zG.exe` | 26.06 x64 (C++ Win32 GUI helper) | LGPL-2.1 / BSD-3-Clause | PASS (0 unresolved imports, `RC=0`, 37.99ms) | CLI | n/a |
| `tracy-csvexport.exe` | 0.15.1 (C++ CLI) | BSD-3-Clause | PASS (`--help`, `RC=0`, 14.09ms) | CLI | n/a |
| `tracy-capture.exe` / `import-chrome` / `merge` / `update` | 0.15.1 (C++ CLI) | BSD-3-Clause | PASS (0 unresolved imports; print full usage text; `tracy-update` unblocked via 3 new exports) | CLI | n/a |

## Regression Re-Verification (Existing Live Wayland Apps)

| App | Version / Stack | Status | Capture | Dims & Hash |
| --- | --- | --- | --- | --- |
| `7zFM.exe` | 26.06 x64 (C++ Win32) | Regression PASS (byte-identical to Wave 5) | `7zfm_w6.png` | `1286x770`, 2,971,723 B, `af8b7128194eb0fc` |
| `Notepad4.exe` | v26.12r6496 (C/C++ Win32 + Scintilla) | Regression PASS (byte-identical to Wave 5) | `notepad4_w6.png` | `1054x1098`, 3,473,302 B, `b94c2cbe1416bb64` |
| `SciTE.exe` | 5.5.2 (C++ Win32 + Scintilla) | Regression PASS (byte-identical to Wave 3/4/5) | `scite_w6.png` | `582x790`, 1,380,303 B, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | Regression PASS (byte-identical to Wave 3/4/5) | `putty_w6.png` | `531x540`, 860,893 B, `5d26e9fc902f8868` |
| `rfxgen.exe` | v5.0 (C Raylib/Raygui + miniaudio) | Regression PASS (byte-identical to Wave 3/4/5) | `rfxgen_w6.wgl.png` | `642x605`, 1,165,988 B, `b49d19ed002eb754` |
| `tic80.exe` | 1.4.1 (C/D3D11 to Vulkan) | Regression PASS (`RC=0`, visually verified striped boot screen + cursor) | `tic80_w6.png` | `1024x576`, 34,675 B, `24cd36ba9a56cb46` |
| `zls.exe` | 0.17.1 (Zig Language Server) | Regression PASS (`--version`, `RC=0`) | CLI | n/a |

## Investigation Notes / Remaining Gaps

- `Notepad3.exe` 7.26.602.1 `SW_HIDE` trace: `Scintilla` (`0x10002`, `style=0x44000000`) and `SysListView32` (`0x10003`, `style=0x46000000`) are created without `WS_VISIBLE`; `Notepad3` explicitly calls `ShowWindow(0x10002, SW_HIDE)` before creating `Notepad3` (`0x10001`), later creates a second toolbar/rebar/statusbar set (`0x10009..0x1000b`), and resizes both `0x10002` and `0x10003` to `980x1088` via `SetWindowPos(..., flags=0x14)` (`SWP_NOZORDER | SWP_NOACTIVATE`) without issuing `ShowWindow(SW_SHOW)` in the 6s capture window. Left as a follow-up investigation.
- `rTexPacker` and `rTexViewer` were verified to be commercial closed-source apps under `raylibtech` (no public GitHub releases); tested permissive zlib siblings `rguiicons.exe` v4.0 and `riconpacker.exe` v3.0 instead.
- `crates/al-shader`: follow-up recommended to accept legacy HLSL `sampler` declarations natively so `d3dcompiler.rs` preprocessing can be retired.

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS (`FMT_RC=0`)
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`CLIPPY_RC=0`, 0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`DUP_RC=0`, 1 passed)
- `cargo test -p al-hle`: PASS (`HLE_RC=0`, 821 unit + 16 + 8 + 7 + 8 + 8 + 1 + 4 passed, 0 failed, 1 ignored)
- `cargo test -p al-runtime`: PASS (`RT_RC=0`, 199 unit + 11 + 2 + 6 + 4 + 1 + 2 + 1 + 2 passed, 0 failed, 2 ignored)
