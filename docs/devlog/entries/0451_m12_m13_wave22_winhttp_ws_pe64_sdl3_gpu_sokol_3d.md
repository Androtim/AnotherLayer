# Entry 0451: M12+M13 Wave 22 (Live Win64 PE64 WinHttpWebSocket E2E, SDL3 SDL_GPU D3D12 Textured 3D Scene, and Official Sokol 3D/MRT/Shadows/Instancing)

Date: 2026-12-21
Branch: `entry451-m12-m13-wave22-winhttp-websocket-live-pe64-d3d12-sdl3-apps` (base `70c574d`)

## Summary

Wave 22 completes the first live Win64 PE64 `WinHttpWebSocket*` end-to-end verification (M13 milestone, exercising PRs #89 and #90 end-to-end on real compiled C executables importing directly from `WINHTTP.dll`), adds a richer official **SDL3 3.2.30 `SDL_GPU` (D3D12 backend)** textured and depth-tested animated 3D scene, runs 4 unmodified official **Sokol (`floooh/sokol-samples`, MIT)** 3D/MRT/shadow/instancing samples over both **D3D11** and **GLCore33** live on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg), and re-verifies all 7 prior Wayland and audio regressions.

No bugs were uncovered in `al-hle` or `al-runtime` after rebuilding `release/al-run` on `70c574d` (an initial run against the pre-PR #90 `debug/al-run` binary correctly rejected `WinHttpWebSocketClose` and `WinHttpWebSocketQueryCloseStatus` as unresolved, confirming real static PE64 import resolution). Only this devlog file was added on the branch; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, `crates/al-loader`, `crates/al-hle`, and `crates/al-runtime` were left untouched.

## Wave 22 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Stack / Details | Result & Visual Notes |
| --- | --- | --- |
| `winhttp_ws_live_client.exe` | Native Win64 C (Zig 0.15.2 `cc`, 13 static `WINHTTP.dll` imports, zero dynamic lookups) vs live local RFC 6455 Python stdlib server (`--no-gpu`) | `rc=0`, server `rc=0`, `hle_calls=43`, `hle_errors=0`, `live_com_leaked=0`, `winhttp.dll=26`, `wall=95.70ms`. Verified HTTP `101` upgrade, UTF-8 text roundtrip, server Ping to automatic client Pong (`al-ping-42`) while receiving text, fragmented UTF-8 send and receive reassembly (2 frames each way), 256-byte binary frame (16-bit extended length), 12000-byte binary frame (multi-chunk receive slicing over 8192 B), and clean `WinHttpWebSocketClose(1000, "bye-al")` + `WinHttpWebSocketQueryCloseStatus(1000, "ack-al")`. |
| `winhttp_ws_shutdown_client.exe` | Native Win64 C (static `WINHTTP.dll` imports) vs live local RFC 6455 server (`--no-gpu`) | `rc=0`, server `rc=0`, `hle_calls=30`, `hle_errors=0`, `live_com_leaked=0`, `winhttp.dll=20`, `wall=50.37ms`. Verified `WINHTTP_OPTION_HANDLE_TYPE == 4`, `WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT` roundtrip (`2500` ms), `WinHttpWebSocketShutdown(1000, "half")`, `ERROR_INVALID_OPERATION` (`4317`) on send-after-shutdown, continued receive of final text frame + `CLOSE_BUFFER`, and `WinHttpWebSocketQueryCloseStatus(1001, "srv-bye")`. |
| `sdl3_gpu_w22_scene.exe` | Official SDL3 3.2.30 `SDL_GPU` (`direct3d12`), runtime `d3dcompiler_47.dll` DXBC SM5.0 shaders (`formats=0xc`, DXBC + DXIL reported), 3 uploaded 256x256 RGBA8 textures, linear wrap sampler, `D32_FLOAT` depth buffer, animated camera orbit and dual point lights (`960x640`) | `rc=0`, `hle_errors=0`, `live_com_leaked=6`, `alsc_hits=10 alsc_misses=2`, `pso_compiled=1`, `presented=14`, `wall=486.99ms`, `non_black_px=614400`, `sha256=7658a2d44c62ba21`. Visually verified checkerboard tile floor, pedestal and 3 braced wooden crates, interlocking lit golden and cyan torus rings, and amber/cyan orbiting light marker cubes with crisp depth occlusion. |
| `instancing-sapp_d3d11.exe` | Unmodified official Sokol `instancing-sapp.c` (`floooh/sokol-samples`, MIT), `sokol-shdc.exe` run natively in `al-run`, D3D11 (`800x600`, 12 and 120 frames) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=1`, `12f`: `non_black_px=482` (`sha256=6027d5680ad30f6d`); `120f`: `presented=121`, `non_black_px=13316` (`sha256=15fc18dc5c47c1be`). Visually verified colorful instanced particle fountain expanding cleanly across frames. |
| `instancing-sapp_gl.exe` | Same unmodified Sokol sample, GLCore33 (`800x600`, 12 and 120 frames) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `12f`: `non_black_px=357` (`sha256=326cbd7c37cddadf`); `120f`: `non_black_px=12104` (`sha256=25f55be34947d87e`). Visually matched D3D11 particle fountain cleanly. |
| `mrt-sapp_d3d11.exe` | Unmodified official Sokol `mrt-sapp.c`, 3-target MRT offscreen pass + fullscreen composite, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=3`, `presented=13`, `wall=349.09ms`, `non_black_px=480000`, `sha256=dcf5adaed99f91a0`. Visually verified RGB debug previews bottom-left and crisp chromatic offset cube composite. |
| `mrt-sapp_gl.exe` | Same unmodified Sokol sample, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=332.11ms`, `non_black_px=480000`, `sha256=5aaeb83f9824a808`. Visually matched D3D11 MRT composite and all 3 bottom-left previews. |
| `shadows-sapp_d3d11.exe` | Unmodified official Sokol `shadows-sapp.c`, RGBA8 encoded shadow map pass + lit receiver pass, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=3`, `presented=13`, `wall=332.27ms`, `non_black_px=480000`, `sha256=349daac45f23f8f7`. Visually verified crisp cube, sharp projected shadow on golden plane, and shadow-map inset bottom-right. |
| `shadows-sapp_gl.exe` | Same unmodified Sokol sample, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=316.94ms`, `non_black_px=480000`, `sha256=57bd3d2f232d3f1e`. Visually matched D3D11 shadow pass and inset. |
| `offscreen-sapp_d3d11.exe` | Unmodified official Sokol `offscreen-sapp.c` (`sokol_shape.h`), offscreen render-to-texture torus grid mapped onto lit sphere, D3D11 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `pso_compiled=2`, `presented=13`, `wall=313.41ms`, `non_black_px=480000`, `sha256=b0e1c4bfe444941d`. Visually verified crisp shaded sphere wrapped in lit rainbow donuts. |
| `offscreen-sapp_gl.exe` | Same unmodified Sokol sample, GLCore33 (`800x600`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=296.90ms`, `non_black_px=480000`, `sha256=b9aa596d9db75485`. Visually matched D3D11 offscreen texture-mapped sphere. |

All 4 Sokol `.glsl` shader definitions were compiled to dual `hlsl5:glsl430` C headers using `sokol-shdc.exe` running natively inside `al-run --no-gpu` (`0` `hle_errors`, `0` `live_com_leaked`).

## Regression Re-Verification (7 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `sha256=a33a16ffb6d066dc` (identical to Wave 21). Visually confirmed all 4 live populated virtual ListView rows (`Computer`, `Documents`, `Network`, `\\.`) via `LVN_GETDISPINFOW` and `0 / 4 object(s) selected` status bar. |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `sha256=1039bcb503800e46` (identical to Wave 21). Visually verified crisp menus, toolbar, Scintilla lines 1-3, and status bar. |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=226.50ms`, `sha256=663ba0ddcb921fc5` (identical to Wave 21). |
| `sqlite3_win32_browser.exe` | PASS | `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=fbc721efcefa7c82` (identical to Wave 21). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=454.32ms`, `non_black_px=970830`, `sha256=9f0e7399d8a2e0ca` (captured at `Frame 13`). Visually verified ImPlot, ImNodes, HLSL ColorTextEdit, and inspector panels. |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `frames=12 tiles=48 wait_all_ok=12 srw_reads=52 vprotect=OK`, `sha256=3899d69b8d5e1337` (identical to Wave 21). |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=286.81ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`985` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 22 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w22`): `57M`
- WSL disk usage (`df -h /`): `84G` used, `873G` available (`9%` used)
