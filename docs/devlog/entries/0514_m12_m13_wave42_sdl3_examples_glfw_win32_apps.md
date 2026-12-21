# Entry 0514: M12+M13 Wave 42 (Official SDL3 3.4.22 Example Suite, Official GLFW 3.4 + Dear ImGui, WGL Capture-Order & Idle WaitMessage Fixes)

Date: 2026-12-21
Branch: `entry514-m12-m13-wave42-sdl3-examples-glfw-win32-apps` (base `ebea107`)

## Summary

Wave 42 compiled and ran **29 official unmodified `libsdl-org/SDL` `release-3.4.22` examples** (zlib license) against unmodified `SDL3.dll` 3.4.22 (plus a 4-backend probe covering `direct3d11`, `opengl`, `direct3d12`, and `software`), **10 official unmodified GLFW 3.4 C examples** plus **Dear ImGui 1.91.9 `example_glfw_opengl3.exe`** against official `glfw3.dll` 3.4 (zlib license), caught and fixed two real WGL/Win32 bugs in `crates/al-hle/src/win64_os_ext/`, and re-verified **10/10 standard desktop and audio regressions** bit-for-bit against Waves 37-41 in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- **Official unmodified `SDL3.dll` 3.4.22 examples (`28/29` passed, `rc=0`, `hle_errors=0`, `live_com_leaked=0`)**:
  - `16/16` `renderer/` examples passed with crisp rendered PNGs verified via `read_file`, including `17-read-pixels` (D3D11 render-target readback dithered to 1-bit monochrome texture), `18-debug-text`, and `19-affine-textures` (3D affine-textured cube).
  - `5/5` `audio/` examples passed (`01-simple-playback`, `02-simple-playback-callback`, `03-load-wav`, `04-multiple-streams`, `05-planar-data`), with `avrt.dll=2` and `ole32.dll=20` confirming live WASAPI session initialization.
  - `2/2` `misc/` examples passed (`01-power`, `02-clipboard`).
  - `4/4` `demo/` examples passed (`01-snake`, `02-woodeneye-008`, `03-infinite-monkeys`, `04-bytepusher`).
  - `1/2` `input/` examples passed (`01-joystick-polling`, detecting `"Xbox 360 Wireless Controller"` via `xinput1_4.dll=18` and `hid.dll=2`). `03-gamepad-polling` exited early looking for the optional `gamepad_front.png` bitmap asset not extracted from `test/`.
  - All 4 `SDL3.dll` renderer backends (`direct3d11`, `opengl`, `direct3d12`, `software`) passed explicitly via `SDL_SetHint(SDL_HINT_RENDER_DRIVER, ...)` with matching pixel-clean PNGs, `rc=0`, `hle_errors=0`, and `live_com_leaked=0`.
- **Official unmodified GLFW 3.4 (`glfw3.dll`) + Dear ImGui 1.91.9 (`11/11` passed)**:
  - All 10 official GLFW 3.4 C examples (`boing`, `gears`, `heightmap`, `offscreen`, `particles`, `sharing`, `splitview`, `triangle-opengl`, `wave`, `windows`) plus `example_glfw_opengl3.exe` built and ran with `rc=0`, `exit_code=0`, `hle_errors=0`, and `live_com_leaked=0`.
  - `glfw_offscreen.exe` rendered into an offscreen OpenGL framebuffer, read it back via `glReadPixels`, and wrote a crisp RGB triangle to `offscreen.png` via `stb_image_write`.
- **Two real WGL/Win32 bugs caught and fixed in `crates/al-hle/src/win64_os_ext/`**:
  1. `glfw_splitview.exe --max-frames 5` hung until `timeout 45` (`rc=124`) because after drawing its scene it calls `glfwWaitEvents()` -> Win32 `WaitMessage()`, and `hle_wait_message` never closed event-driven WGL windows under a finite frame limit.
  2. `hle_gdi32_swap_buffers` called `active_egl.swap_buffers(surf)` **before** calling `read_framebuffer_rgba_tight`, reading back an uninitialized post-swap back buffer; and GLFW emits an empty window-init `SwapBuffers` #1 before `gladLoadGL` loads GL procs (`resolved_procs=9`), causing `glfw_splitview` to capture a completely black frame (`non_black_px=0`).
  - After fixing both (pre-swap capture, retry-on-blank capture when `prev_capture_non_black == Some(0)`, and 500ms idle `WaitMessage()` close when `auto_close_after_swaps > 0 && session_swaps > 0`), `glfw_splitview.exe --max-frames 5` exited in **`941.96ms`** with **`rc=0`, `hle_errors=0`, `live_com_leaked=0`, and `non_black_px=202,784`**, showing all 4 scissored torus split views cleanly.
- **10/10 standard desktop and audio regressions** matched Waves 37-41 bit-for-bit.
- Kept all Wave 42 sources, binaries, and PNG captures strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w42` (`223M`).

## Real Bugs Found and Fixed

1. **Event-driven `WaitMessage()` hang under `--max-frames N` (`wgl_linux_bridge.rs`, `sdl3_raylib_wgpu.rs`)**
   - Symptom: `glfw_splitview.exe --max-frames 5` blocked in `glfwWaitEvents()` -> `user32.dll!WaitMessage` until `timeout 45` (`rc=124`).
   - Root cause: `hle_gdi32_swap_buffers` only posted `CloseRequested` when `session_swaps == auto_close`. Apps that render on demand and then call `WaitMessage()` stop swapping before hitting `auto_close`, so `hle_wait_message` slept forever.
   - Fix: Added `last_swap_hwnd`, `last_swap_at`, and `idle_close_sent` to `WglBridgeState` (reset in `configure_capture_and_auto_close` and `reset_capture_and_auto_close`), pure policy helper `should_close_idle_wait`, and `maybe_close_idle_wait_message` (`500ms` idle timeout after at least one swap when `auto_close_after_swaps > 0` and no messages are pending). Called from `hle_wait_message` when the message queue is empty.

2. **Post-swap WGL framebuffer capture order & blank init swap (`wgl_linux_bridge.rs`)**
   - Symptom: `glfw_splitview_f1.png` was completely black (`non_zero=false`, `non_black_px=0`). `AL_WGL_TRACE=1` showed GLFW issued an empty window-init `SwapBuffers #1` (`resolved_procs=9`) before `gladLoadGL`, followed by the real 4-view scene on `SwapBuffers #2` (`resolved_procs=518`).
   - Root cause: `hle_gdi32_swap_buffers` called `active_egl.swap_buffers(surf)` before `read_framebuffer_rgba_tight`, and only captured at `session_swaps == target`.
   - Fix: Moved `read_framebuffer_rgba_tight` capture **before** `active_egl.swap_buffers(surf)` and added pure helper `should_capture_before_swap` that captures swap #1, retries if the prior captured frame was completely black (`prev_capture_non_black == Some(0)`), and overwrites at `session_target`.

## Unit Tests Added (Headless-CI Safe)

- `crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs`: `entry514_wgl_capture_trigger_and_idle_wait_close_policy` (pure policy test covering `should_capture_before_swap` and `should_close_idle_wait`; zero live EGL, Vulkan, or GPU dependency).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/wgl_linux_bridge.rs`
- `crates/al-hle/src/win64_os_ext/sdl3_raylib_wgpu.rs`
- `docs/devlog/entries/0514_m12_m13_wave42_sdl3_examples_glfw_win32_apps.md`

`crates/al-hle/src/d3d12_com.rs`, `crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 42 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

### Official Unmodified `SDL3.dll` 3.4.22 Examples (28/29 `rc=0`, `hle_errors=0`, `live_com_leaked=0`)

| Example | Wall | Non-Black Px | Capture SHA-256 (16) | Visual Check |
| --- | --- | --- | --- | --- |
| `renderer/01-clear` | `302.03ms` | `307,200` | `79cff97869bcd571` | Solid bright green clear |
| `renderer/02-primitives` | `335.85ms` | `307,200` | `d8dceaee576c28df` | Blue fill rect, red points, green outline, yellow diagonal X |
| `renderer/03-lines` | `402.18ms` | `307,200` | `3e6167b2d5778704` | Green outline tree, brown trunk, rainbow radial sunburst |
| `renderer/04-points` | `396.52ms` | `499` | `f8f1d3a8738523a0` | Crisp white starfield points |
| `renderer/05-rectangles` | `432.90ms` | `56,990` | `b6a9137154061f96` | Red/green nested rects, blue fill, white staircase |
| `renderer/06-textures` | `823.20ms` | `131,262` | `73decf2ce7110fff` | Triple textured `SDL` stone logo (`sample.png`) |
| `renderer/07-streaming-textures` | `408.21ms` | `286,950` | `323cf08dd5bd1f73` | Centered streaming square with moving green scan bar |
| `renderer/08-rotating-textures` | `646.08ms` | `44,279` | `63181010ca2d879c` | Clean rotated `SDL` stone logo |
| `renderer/09-scaling-textures` | `856.68ms` | `127,610` | `810951e675161f53` | Crisp horizontally scaled `SDL` stone logo |
| `renderer/10-geometry` | `456.16ms` | `81,215` | `d9660425922c27bf` | RGB vertex-color triangle + textured triangle & quad |
| `renderer/11-color-mods` | `508.30ms` | `122,135` | `74c12006eb4a992c` | Blue, green, and red color-modulated `SDL` logos |
| `renderer/14-viewport` | `793.35ms` | `111,936` | `8feec9344a060c97` | Clipped multi-viewport `SDL` logo tiles |
| `renderer/15-cliprect` | `673.80ms` | `289,949` | `98df39c5d3eea2f9` | Top-left clipped `SDL` texture region over dark gray |
| `renderer/17-read-pixels` | `584.70ms` | `62,538` | `38ac9d1161483190` | D3D11 readback converted to red/white/black dithered corner preview |
| `renderer/18-debug-text` | `2180.26ms` | `7,217` | `1264373bd6f440aa` | Crisp colored, scaled, and ASCII debug text |
| `renderer/19-affine-textures` | `793.84ms` | `269,481` | `827be4597697d082` | 3D affine-textured cube on blue clear |
| `audio/01-simple-playback` | `742.64ms` | `0` (clear) | `92219453ddf102b9` | WASAPI active (`avrt.dll=2`, `ole32.dll=20`), clean exit |
| `audio/02-simple-playback-callback` | `509.25ms` | `0` (clear) | `92219453ddf102b9` | WASAPI active (`avrt.dll=2`, `ole32.dll=20`), clean exit |
| `audio/03-load-wav` | `488.47ms` | `0` (clear) | `92219453ddf102b9` | Loaded `sample.wav`, WASAPI active, clean exit |
| `audio/04-multiple-streams` | `499.88ms` | `0` (clear) | `92219453ddf102b9` | Loaded `sample.wav` + `sword.wav`, WASAPI active, clean exit |
| `audio/05-planar-data` | `670.12ms` | `20,000` | `21eb1c0d6e93663a` | Crisp blue `LEFT` / `RIGHT` squares, WASAPI active |
| `misc/01-power` | `431.88ms` | `307,200` | `d578bfa5066b67b6` | `"Plugged in, no battery available."` on dark green |
| `misc/02-clipboard` | `356.91ms` | `263,476` | `33ab6cb223248483` | Timestamp banner + red copy/paste buttons |
| `demo/01-snake` | `436.54ms` | `2,880` | `24c7c8a35cc6252a` | Yellow food cell + 3 blue segments on black |
| `demo/02-woodeneye-008` | `312.22ms` | `3,695` | `6aa34054fcf296e9` | 3D floor grid, corner line, and center crosshair |
| `demo/03-infinite-monkeys` | `328.33ms` | `783` | `e54a130bb83cd6da` | `"Jabber"` + `"Monkeys: 100 - 0H:0M:0S"` |
| `demo/04-bytepusher` | `424.41ms` | `9,644` | `7542498aeb807e73` | File drop prompt + `"renderer: direct3d11"` |
| `input/01-joystick-polling` | `328.59ms` | `21,366` | `76bd11c7de27f8ac` | `"Xbox 360 Wireless Controller"` (`xinput1_4.dll=18`, `hid.dll=2`) |
| `input/03-gamepad-polling` | skipped | N/A | N/A | Requires optional `gamepad_front.png` bitmap asset |

### Explicit `SDL3.dll` 3.4.22 4-Backend Probe (`sdl3_backend_probe.exe`)

| Requested / Actual Driver | Wall | Non-Black Px | Capture SHA-256 (16) | Key Tracked DLLs |
| --- | --- | --- | --- | --- |
| `direct3d11` / `direct3d11` | `338.87ms` | `307,200` | `6c35c91ebb2dea5c` | `d3d11.dll=1`, `dxgi.dll=4` |
| `opengl` / `opengl` | `450.98ms` | `307,200` | `3b9fd29014b8460c` | `opengl32.dll=111`, `dxgi.dll=3` |
| `direct3d12` / `direct3d12` | `518.30ms` | `307,200` | `4b4569f27aae4b42` | `d3d12.dll=1`, `dxgi.dll=4` |
| `software` / `software` | `346.71ms` | `307,200` | `17b6b9f275ceb78b` | GDI software present |

All four captures matched visually with crisp orange fill rectangle, rainbow checkerboard texture, and driver label.

### Official Unmodified GLFW 3.4 (`glfw3.dll`) + Dear ImGui 1.91.9 (11/11 `rc=0`, `hle_errors=0`, `live_com_leaked=0`)

| App | Post-Fix Wall | Size | Non-Black Px | Capture SHA-256 (16) | Visual Check |
| --- | --- | --- | --- | --- | --- |
| `glfw_boing.exe` | `808.63ms` | `400x400` | `160,000` | `0ce3db4dc05b5bbf` | Checkered red/white sphere, purple grid, shadow |
| `glfw_gears.exe` | `503.97ms` | `300x300` | `17,376` | `50bc84856996c8e4` | Lit red, blue, and green interlocking 3D gears |
| `glfw_heightmap.exe` | `845.86ms` | `800x600` | `38,292` | `e916c038755c7251` | Green vertex heightmap mesh |
| `glfw_offscreen.exe` | `390.59ms` (no `--capture`) | `640x480` | `offscreen.png` written | `22,510 B` file | Crisp RGB triangle via `glReadPixels` + `stb_image_write` |
| `glfw_particles.exe` | `1842.64ms` | `640x480` | `307,200` | `3d16f82377a847d7` | Lit checkerboard floor, brass pedestal, glowing fountain |
| `glfw_sharing.exe` | `822.43ms` | `400x400` | `159,375` | `4a4d0e6d851c561b` | Shared-context purple procedural texture |
| `glfw_splitview.exe` | `941.96ms` (fixed) | `500x500` | `202,784` | `9da7eb10aef225ea` | Fixed from `rc=124` + black: 3 ortho wireframe + 1 lit torus view |
| `glfw_triangle-opengl.exe` | `868.10ms` | `640x480` | `34,547` | `b00968766a11b595` | Smooth RGB rotating triangle |
| `glfw_wave.exe` | `690.10ms` | `640x480` | `81,713` | `206e495a45687bd2` | Colorful 3D rippling surface |
| `glfw_windows.exe` | `566.73ms` | `216x216` | `46,656` | `de996405bdbbec9c` | Solid orange window clear (4-window test) |
| `example_glfw_opengl3.exe` | `1794.89ms` | `1280x720` | `921,600` | `b8808b7bf1b0a313` | Crisp Dear ImGui `1.91.9 (19190)` over `glfw3.dll` 3.4 |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-41). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-41). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=572.40ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-41). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-41). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=619.12ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-41). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=657.62ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-41). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=326.98ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-41). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=769.83ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-41). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=389.54ms`, `sha256=3899d69b8d5e1337` (MATCH vs Waves 37-41). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=332.14ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1018` passed, `0` failed, `1` ignored)
- Wave 42 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w42`): `223M`
- Disk usage: WSL `/` `89G` used (`868G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.9G` free)
