# Entry 0510: M12+M13 Wave 40 (PuTTY DeleteMenu Loop, Disabled Controls, WSAAsyncSelect, Unmodified Dear ImGui DX12, and 25 New Raylib 5.5 Binaries)

Date: 2026-12-21
Branch: `entry510-m12-m13-wave40-putty-ui-imgui-dx12-sokol-raylib` (base `783a850`)

## Summary

Wave 40 closed every real-world Win32 UI and runtime follow-up uncovered on official upstream PuTTY in Entry 0507, brought up official unmodified Dear ImGui 1.91.9 on Win32 + DirectX 12, added 25 more unmodified official Raylib 5.5 C binaries, and verified 10/10 standard desktop and audio regressions under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- **Three real Win32 / Winsock bugs fixed in `al-hle` and `al-runtime`:**
  1. **`RemoveMenu` / `DeleteMenu` infinite loop (`crates/al-hle/src/win64_os_ext/godot_user32_final_n_z.rs`)**: `gdb` backtraces proved both `putty.exe` (`99%` CPU) and `pterm.exe` (`99%` CPU) spun forever in `while (DeleteMenu(sysmenu, 0, MF_BYPOSITION)) {}` because `remove_menu` returned `1` (`TRUE`) for missing items on lazily-adopted menus (`!strict_items`). Fixing `remove_menu` to return `0` with `ERROR_MENU_ITEM_NOT_FOUND` dropped both binaries from `timeout 45` (`rc=124`) to sub-second exits (`pterm.exe`: `106.37ms`, `exit_code=0`).
  2. **Disabled dialog control styling and hidden modeless dialog visibility (`crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**: Threaded `enabled: bool` (`WS_DISABLED` `0x0800_0000` and `is_window_disabled(c.hwnd)`) through `DialogPaintControl` in both `paint_linux_dialog` and `collect_toplevel_controls_recursive`, with classic etched gray text (`CLR_GRAYTEXT` plus `(+1, +1)` `CLR_BTNHIGHLIGHT`), `CLR_BTNFACE` backgrounds for disabled edits and combo boxes, and `DFCS_INACTIVE` glyphs. Preserved template `WS_VISIBLE` (`0x1000_0000`) in `linux_create_dialog_param` so hidden modeless dialogs (such as `pterm.exe`'s preloaded `About PuTTY` dialog) are not painted or captured before being shown, while ensuring `linux_dialog_box_param` still shows modal dialogs. Visually confirmed `puttygen.exe` renders `Save public key` and `Save private key` etched gray (`sha256=e5a9c4f2b845c703`).
  3. **`ws2_32!WSAAsyncSelect` (`crates/al-hle/src/win64_os_ext/cli_batch5_ext.rs`)**: Once unblocked from `DeleteMenu`, `putty.exe` immediately hit `RIP=0x0` (`EXCEPTION_ACCESS_VIOLATION`) calling dynamically loaded `p_WSAAsyncSelect`. Implemented `hle_wsa_async_select` validating non-null `HWND` (`WSAEINVAL`) and socket membership via `WinsockSandbox::poll` (`WSAENOTSOCK`). Re-running `putty.exe` opened its live black terminal window with the green block cursor, surfaced its authentic `PuTTY Fatal Error: Network error: Socket is not connected` MessageBox, and exited cleanly (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=327.89ms`, `sha256=e55cf8174e248cab`).
- **Official unmodified Dear ImGui 1.91.9 `example_win32_directx12.exe`** compiled straight from `ocornut/imgui` (`main.cpp` + `imgui_impl_win32.cpp` + `imgui_impl_dx12.cpp`, linked with `-ld3d12 -ld3dcompiler_47 -ldxgi -ldwmapi`) ran cleanly on the first try (`rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=3`, `1280x800`, `wall=477.07ms`, `sha256=4c58dccf2268197c`).
- **25 brand-new unmodified official Raylib 5.5 C examples** (`11 shapes_*`, `10 core_*`, `1 shaders_*`, `1 models_*`, `2 audio_*`) built, ran with `rc=0`, `hle_errors=0`, `live_com_leaked=0`, and passed visual inspection via `read_file`. Remaining untested Sokol samples in the local cache all depend on `cimgui.h` or `modplug.h`.
- **10/10 standard regressions** matched Waves 37, 38, and 39 bit-for-bit.
- Kept all Wave 40 binaries, helper objects, and PNG captures strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w40` (`207M`).

## Real Bugs Found and Fixed

1. **`RemoveMenu` / `DeleteMenu` infinite loop (`crates/al-hle/src/win64_os_ext/godot_user32_final_n_z.rs`)**
   - Symptom: `putty.exe` (`99%` CPU) and `pterm.exe` (`99%` CPU) hung until timeout, compared with `6%` CPU on `7zFM.exe`.
   - Diagnosis: Launching both under `gdb` showed the guest main thread stuck in `hle_delete_menu -> GodotUser32FinalNZState::remove_menu` on `HMENU 0x4d4e0002` with `u_position=0, u_flags=MF_BYPOSITION (0x400)`.
   - Root cause: `remove_menu` returned `Ok(())` (`1`) when an item was absent and `!menu.strict_items`.
   - Fix: Always return `Err(ERROR_MENU_ITEM_NOT_FOUND)` (`0`) when the target menu item does not exist.

2. **Disabled dialog control etching and modeless `WS_VISIBLE` (`crates/al-hle/src/win64_os_ext/gdi_raster.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Symptom: `puttygen.exe` drew disabled `Save public key` and `Save private key` buttons as enabled text; `pterm.exe` captured an empty preloaded `About PuTTY` dialog before calling `ShowWindow(SW_HIDE)`.
   - Fix: Added `pub enabled: bool` to `DialogPaintControl`, added `draw_control_text` for classic Win32 etched disabled labels, passed `DFCS_INACTIVE` into `draw_frame_control` for disabled checkboxes/radios/combo arrows/push buttons, used `CLR_BTNFACE` backgrounds for disabled edits and combo boxes, threaded `WS_DISABLED` and `is_window_disabled` in `linux64_exec.rs`, and respected template `WS_VISIBLE` inside `linux_create_dialog_param` while keeping modal `linux_dialog_box_param` dialogs visible.

3. **Missing `ws2_32!WSAAsyncSelect` (`crates/al-hle/src/win64_os_ext/cli_batch5_ext.rs`)**
   - Symptom: After fixing `DeleteMenu`, `putty.exe` exited with `EXCEPTION_ACCESS_VIOLATION` executing `RIP=0x0` with arguments `rcx=0x1000, rdx=0x10024, r8=0x8005, r9=0x3f`.
   - Diagnosis: Disassembly at RVA `0x2c2c3` confirmed an indirect call through the dynamically resolved `WSAAsyncSelect` pointer.
   - Fix: Implemented and cataloged `ws2_32.dll!WSAAsyncSelect` (updating the `cli_batch5_ext` export count assertion from `55` to `56`).

## Unit Tests Added (Headless-CI Safe)

- `crates/al-hle/src/win64_os_ext/godot_user32_final_n_z.rs`: `entry510_remove_menu_missing_item_returns_false_for_adopted_menu` (verifies empty lazily-adopted menu returns `0` with `ERROR_MENU_ITEM_NOT_FOUND` for both `MF_BYPOSITION` and `MF_BYCOMMAND`).
- `crates/al-hle/src/win64_os_ext/gdi_raster.rs`: `entry510_disabled_dialog_controls_render_grayed` (synthetic `GdiFramebufferStore`, verifies disabled button and combo box differ from enabled controls and use `CLR_GRAYTEXT` `0x6D6D6D`).
- `crates/al-hle/src/win64_os_ext/cli_batch5_ext.rs`: `entry510_wsa_async_select_validates_socket_and_hwnd` (verifies `WSAEINVAL` for null `HWND` and `WSAENOTSOCK` for an unknown socket handle via `WinsockSandbox::get_last_error`).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/cli_batch5_ext.rs`
- `crates/al-hle/src/win64_os_ext/gdi_raster.rs`
- `crates/al-hle/src/win64_os_ext/godot_user32_final_n_z.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `docs/devlog/entries/0510_m12_m13_wave40_putty_ui_imgui_dx12_sokol_raylib.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 40 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

### PuTTY & Official Dear ImGui 1.91.9 DX12

| App | Stack / Mode | Result & Visual Notes |
| --- | --- | --- |
| `putty.exe` | Official MIT Win32 native | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=327.89ms`, `sha256=e55cf8174e248cab`. Opens live black terminal with green cursor block, shows `Socket is not connected` MessageBox, exits cleanly. |
| `puttygen.exe` | Official MIT Win32 native | `rc=1`, `exit_code=1`, `hle_errors=0`, `live_com_leaked=0`, `wall=244.52ms`, `sha256=e5a9c4f2b845c703`. `Save public key` and `Save private key` render visually etched grayed-out. |
| `pterm.exe` | Official MIT Win32 native | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=106.37ms`. No longer hangs or captures hidden empty `About PuTTY` dialog; reports `CreateProcess: Error 2` and exits cleanly. |
| `example_win32_directx12.exe` | Unmodified Dear ImGui 1.91.9 Win32+DX12 (`1280x800`) | `rc=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `blits=3`, `wall=477.07ms`, `sha256=4c58dccf2268197c` (initial run `770.96ms`). Pixel-perfect `Hello, world!` and `Dear ImGui Demo` (`1.91.9 (19190)`). |

### 25 New Unmodified Raylib 5.5 C Binaries (All `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`)

| App | Wall | Capture SHA-256 (16) | Visual Check |
| --- | --- | --- | --- |
| `audio_raw_stream.exe` | `5522.90ms` | `a905cb7558ca7933` | Crisp 440 Hz red sine waveform buffer |
| `audio_sound_loading.exe` | `446.60ms` | `93d9ae0c1e4bb708` | Clean WAV/OGG trigger prompt |
| `core_2d_camera.exe` | `404.05ms` | `eabd89c7c62c56f8` | Crisp 2D camera scene with crosshair and HUD box |
| `core_2d_camera_mouse_zoom.exe` | `600.43ms` | `3ea560d0d13a9dcf` | Centered red circle on grid with zoom instructions |
| `core_2d_camera_platformer.exe` | `1583.49ms` | `1890e94128b8da4c` | Crisp ledges, red box, yellow marker, mode text |
| `core_3d_camera_first_person.exe` | `321.66ms` | `4cb84323e1546747` | Colored 3D columns with controls and status panels |
| `core_3d_camera_free.exe` | `440.33ms` | `d7b9688edad756f5` | Red 3D cube on perspective grid with info box |
| `core_3d_camera_mode.exe` | `414.66ms` | `3bf1895204d520a6` | Red 3D cube on grid with `1304 FPS` readout |
| `core_3d_camera_split_screen.exe` | `495.28ms` | `cd31158122203971` | Clean dual-viewport 3D split screen |
| `core_basic_screen_manager.exe` | `394.89ms` | `42463e76b2ace782` | Crisp `LOGO SCREEN` with `WAIT for 2 SECONDS...` |
| `core_basic_window.exe` | `403.03ms` | `fe11aa8c86730536` | Crisp `Congrats! You created your first window!` |
| `core_window_letterbox.exe` | `413.00ms` | `5db12caad46964a4` | Clean letterboxed colored bars with virtual mouse readout |
| `models_loading_gltf.exe` | `566.22ms` | `ea64f55f49b15348` | Animated `robot.glb` (`Robot_Dance`) on 3D grid |
| `shaders_shadowmap.exe` | `752.75ms` | `7fde8a21dff1b891` | Robot casting real-time shadow onto blue platform |
| `shapes_basic_shapes.exe` | `453.79ms` | `0152ea55161ce39d` | Circles, gradients, triangles, and concentric hexagons |
| `shapes_bouncing_ball.exe` | `848.57ms` | `c5bb1d1b68a9fde5` | Centered red ball with `1268 FPS` and pause prompt |
| `shapes_collision_area.exe` | `402.04ms` | `2187907c9d5ecd0d` | Top black banner, blue and gold boxes, `1363 FPS` |
| `shapes_easings_ball_anim.exe` | `1488.06ms` | `b00045a115da45dc` | Red circle entering from left edge (frame 3) |
| `shapes_easings_box_anim.exe` | `1303.95ms` | `f8b0650f10829d17` | Black bar descending from top edge with prompt (frame 3) |
| `shapes_easings_rectangle_array.exe` | `1013.94ms` | `e020ce3345560745` | Grid of slightly rotated red squares |
| `shapes_following_eyes.exe` | `1967.47ms` | `1cfb1e2388c50261` | Crisp dual eyes with brown and green irises, `159 FPS` |
| `shapes_logo_raylib.exe` | `2542.07ms` | `9fe56c320603e93f` | Crisp geometric Raylib square logo |
| `shapes_logo_raylib_anim.exe` | `1542.38ms` | `6ee3009fa96aa831` | Frame 3 initial white screen; frame 30 (`939b26c9b5728dc2`, `803.70ms`) shows blinking black square |
| `shapes_rectangle_advanced.exe` | `1198.51ms` | `e7a312086ff75245` | Five smooth gradient rounded-corner bars |
| `shapes_rectangle_scaling.exe` | `554.11ms` | `198c4ef07e05e46c` | Crisp mint-green scalable rectangle with prompt |

## Regression Re-Verification (10 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37/38/39). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37/38/39). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=518.48ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37/38/39). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37/38/39). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=397.06ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37/38/39). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=584.45ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37/38/39). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=291.41ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37/38/39). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=569.65ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37/38/39). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=414.45ms`, `sha256=3899d69b8d5e1337` (MATCH vs Waves 37/38/39). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=330.24ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1016` passed, `0` failed, `1` ignored)
- Wave 40 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w40`): `207M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); `D:\` `1.2T` free
