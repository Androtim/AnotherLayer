# Entry 0454: M12+M13 Wave 23 (Live Win64 PE64 WSS TLS 1.3 WebSockets, Official SDL3+ImGui SDL_GPU D3D12, Raylib 5.5 Instancing/Shaders, and Rich Win32 ComCtl32 Controls)

Date: 2026-12-21
Branch: `entry454-m12-m13-wave23-wss-tls13-pe64-sdl3-imgui-gpu-comctl32` (base `49d47d7`)

## Summary

Wave 23 delivers four milestones strictly on CPU-only WSL Lavapipe Vulkan 1.4 (Wayland/WSLg) with zero external crates:

1. **Live Win64 PE64 encrypted WSS (TLS 1.3) WebSocket E2E (M13):** Wired `WINHTTP_OPTION_SECURITY_FLAGS` (`SECURITY_FLAG_IGNORE_UNKNOWN_CA`, `SECURITY_FLAG_IGNORE_CERT_CN_INVALID`, `SECURITY_FLAG_IGNORE_CERT_DATE_INVALID`, `SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE`) into `winhttp_ext.rs` and `winhttp_ext/transport.rs`, strictly gated to loopback hosts (`127.0.0.0/8`, `::1`, `localhost`). Also added optional `AL_WINHTTP_CA_DER` host CA loading in `linux64_exec.rs` (default-deny when unset and no ignore flag is requested). Verified a compiled native Win64 C client (`winhttp_wss_tls13_client.exe`) importing directly from `WINHTTP.dll` against a live local Python OpenSSL 3.5 TLS 1.3 RFC 6455 server across all three modes: `ignore-ca` (self-signed cert), `strict` (CA-signed ECDSA P-256 chain + SAN `IP:127.0.0.1` with zero ignore flags), and `expect-fail` (rejected with `12029` when neither CA nor ignore flag is provided).
2. **Official Dear ImGui 1.91.9 + Official SDL3 3.2.30 `SDL_GPU` (D3D12):** Compiled unmodified `imgui_impl_sdl3.cpp` and `imgui_impl_sdlgpu3.cpp` (using precompiled DXBC shaders from `imgui_impl_sdlgpu3_shaders.h`) against static `libSDL3.a` and ran a 4-panel dashboard live over Wayland.
3. **Official Raylib 5.5 richer 3D/shader samples:** Built and ran `shaders_mesh_instancing.exe`, `models_waving_cubes.exe`, and `shaders_eratosthenes.exe` with `-DPLATFORM_DESKTOP` (GLSL 330). Diagnosed an upstream Raylib 5.5 shader bug in `examples/shaders/resources/shaders/glsl330/lighting_instancing.vs` where `out vec4 fragColor` is left unwritten while `lighting.fs` computes `colDiffuse * fragColor`, producing transparent `alpha=0` output under strict Mesa llvmpipe 4.5 Core; setting `fragColor = vec4(1.0);` in a local shader copy rendered all 10,000 lit instanced cubes cleanly with zero changes to `shaders_mesh_instancing.c` or AnotherLayer.
4. **Native Win32 ComCtl32 Rich Controls Inspector:** Added `DialogControlKind::TrackBar` (`msctls_trackbar32`) and `DialogControlKind::UpDown` (`msctls_updown32`) in `gdi_raster.rs`, implemented live `ProgressBar` (`Normal`, `Paused`, `Error`, custom bar/background colors), `TrackBar` (groove, active fill, selection range, ticks, 3D thumb, vertical orientation), and `UpDown` arrow rendering, fixed `ComboBox` item/selection lookup in `collect_toplevel_controls_recursive`, wired `TBM_*`, `PBM_*`, 16-bit `UDM_*`, `CB_GETCOUNT`, and `CB_GETCURSEL` message handlers ahead of overlapping `WM_USER` arms in `linux64_exec.rs`, and fixed `strip_mnemonic_prefix` so `&` before whitespace or end-of-string renders literally (`Volume & Dynamics` instead of `Volume _Dynamics`).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/winhttp_ext.rs`
- `crates/al-hle/src/win64_os_ext/winhttp_ext/transport.rs`
- `crates/al-hle/src/win64_os_ext/gdi_raster.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `docs/devlog/entries/0454_m12_m13_wave23_wss_tls13_pe64_sdl3_imgui_gpu_comctl32.md`

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-rhi`, and `crates/al-loader` were left untouched. Zero external crates added.

## Wave 23 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Mode / Stack | Result & Visual Notes |
| --- | --- | --- |
| `winhttp_wss_tls13_client.exe` (`ignore-ca`) | Win64 C (Zig 0.15.2 `cc`), `WINHTTP_FLAG_SECURE` + `SECURITY_FLAG_IGNORE_UNKNOWN_CA` vs OpenSSL 3.5 TLS 1.3 server (`TLS_AES_256_GCM_SHA384`, ALPN `http/1.1`) | `cli_rc=0 srv_rc=0`, `hle_calls=37`, `hle_errors=0`, `live_com_leaked=0`, `winhttp.dll=21`, `wall=95.01ms`. Verified HTTP `101`, encrypted UTF-8 echo, server Ping to automatic Pong, 10240-byte encrypted binary XOR roundtrip, WebSocket close `(1000, "wss-ack")`, and `close_notify=bidirectional`. |
| `winhttp_wss_tls13_client.exe` (`strict`) | Same Win64 PE64 with ZERO ignore flags + `AL_WINHTTP_CA_DER=ca.der` against ECDSA P-256 CA-signed cert (`SAN=IP:127.0.0.1,DNS:localhost`) | `cli_rc=0 srv_rc=0`, `hle_calls=36`, `hle_errors=0`, `live_com_leaked=0`, `winhttp.dll=20`, `wall=97.17ms`. Full X.509 chain, hostname/IP, signature, and `close_notify=bidirectional` verified. |
| `winhttp_wss_tls13_client.exe` (`expect-fail`) | Same Win64 PE64 with zero ignore flags and no CA configured | `cli_rc=0 srv_rc=0`, `WSS_CLIENT_REJECT_OK err=12029` (`ERROR_WINHTTP_CANNOT_CONNECT`), `hle_errors=0`, `live_com_leaked=0`, `wall=5.75ms`. |
| `sdl3_imgui_sdlgpu3_app.exe` | Unmodified Dear ImGui 1.91.9 (`imgui_impl_sdl3.cpp` + `imgui_impl_sdlgpu3.cpp`) + SDL3 3.2.30 `SDL_GPU` (`direct3d12`, `formats=0xc`, precompiled DXBC) | `rc=0`, `hle_errors=0`, `alsc_hits=12 alsc_misses=0`, `pso_compiled=1`, `presented=14`, `wall=159.51ms`, `non_black_px=696320/696320`, `sha256=dc888d6d7969c9bc`. Visually verified 4 crisp panels: Controls, Signal/Bands telemetry plots (zero clipping after `##Signal`/`##Bands` fix), Subsystem Table, and ImDrawList Vector Canvas. |
| `shaders_mesh_instancing.exe` | Unmodified Raylib 5.5 `shaders_mesh_instancing.c` (`-DPLATFORM_DESKTOP`, GLSL 330 `lighting_instancing.vs` + `lighting.fs`; local shader copy sets `fragColor = vec4(1.0);` for upstream Raylib 5.5 unwritten-output bug) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=404.17ms`, `non_black_px=360000/360000`, `sha256=e66b2ffb39bc6b6b`. Visually verified 10,000 lit, gamma-corrected red instanced cubes at `135 FPS`. |
| `models_waving_cubes.exe` | Unmodified Raylib 5.5 `models_waving_cubes.c` (`-DPLATFORM_DESKTOP`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=329.02ms`, `non_black_px=360000/360000`, `sha256=ce7126d87538f2c5`. Visually verified colorful 3D waving cube grid at `225 FPS`. |
| `shaders_eratosthenes.exe` | Unmodified Raylib 5.5 `shaders_eratosthenes.c` (`-DPLATFORM_DESKTOP`, GLSL 330 `eratosthenes.fs`) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=441.16ms`, `non_black_px=360000/360000`, `sha256=bbc94a15df65adb8`. Visually verified 1000x1000 prime sieve color field. |
| `comctl32_inspector.exe` | Native Win32 C ComCtl32 Rich Controls Inspector (TabControl, 3 TrackBars, 3 ProgressBars, ComboBox, UpDown + Buddy Edit, CheckBox, RadioButtons, Buttons, Report ListView, 3-part StatusBar) | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=203.51ms`, `COMCTL32_CHECK tbm_pos=72 sel=20..80 pbm_pos=78 pbm_st2=3 udm_pos=8 cb_cnt=3 cb_sel=0 tab_sel=1`, `non_black_px=545214/545580`, `sha256=28db8f17465f5624`. Visually verified crisp `&` GroupBox captions, blue `20..80` TrackBar selection range, Normal/Paused/Error ProgressBars, populated ComboBox, synced UpDown buddy `8`, ListView rows, TabControl active tab, and multi-part StatusBar. |

## Bugs Uncovered & Fixed

1. **WinHTTP TLS 1.3 ignored `WINHTTP_OPTION_SECURITY_FLAGS` and had no host CA env wiring:** Production `al-run` left `loopback_tls_policy = None`, so any real Win64 PE64 calling `WinHttpOpenRequest(..., WINHTTP_FLAG_SECURE)` failed with `12029` even with `SECURITY_FLAG_IGNORE_UNKNOWN_CA`. Wired `SECURITY_FLAG_IGNORE_*` flags per request/connect/session (strictly loopback-only) plus `AL_WINHTTP_CA_DER` host CA loading.
2. **Shadowed `WM_USER + N` control message arms in `linux64_exec.rs`:** Rust `match` arms for `SB_*`/`RB_*`/`TB_*` (`0x0401`, `0x0404`, `0x0406`, `0x0407`, `0x040A`, `0x040B`, `0x0418`) matched before the new `TrackBar` and `ProgressBar` arms, silently dropping `TBM_SETSEL` (`0x040A`) and several `PBM_*` calls. Moving the class-gated `TrackBar` and `ProgressBar` arms ahead of overlapping arms fixed all of them immediately (confirmed visually by the `20..80` selection highlight on `Trim Range`).
3. **Top-level `ComboBox` text lookup:** `collect_toplevel_controls_recursive` only checked `window_title` instead of `query_dlg_list_items` / `query_dlg_cur_sel`, leaving top-level `CB_ADDSTRING` combo boxes blank.
4. **Win32 `&` mnemonic handling before whitespace:** `strip_mnemonic_prefix` underlined the space in `"Volume & Dynamics"`, rendering `"Volume _Dynamics"`. Fixed to emit literal `&` before whitespace or end-of-string (unit test added).

## Regression Re-Verification (7 Prior Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `sha256=a33a16ffb6d066dc` (identical to Wave 22). Visually confirmed all 4 live virtual ListView rows (`Computer`, `Documents`, `Network`, `\\.`) and `0 / 4 object(s) selected` status bar. |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `sha256=1039bcb503800e46` (identical to Wave 22). Visually verified crisp menus, toolbar, Scintilla lines 1-3, and status bar. |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `wall=223.87ms`, `sha256=663ba0ddcb921fc5` (identical to Wave 22). |
| `sqlite3_win32_browser.exe` | PASS | `SQLITE3_VFS_CHECK ... fails=0`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, visually verified crisp TreeView, ListView rows, SQL panel, and status bar (`sha256=b1f17f4868905aec`). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=320.08ms`, `non_black_px=970830`, captured at Frame 12 (`sha256=320c85cbdc8ac978`). Visually verified ImPlot, ImNodes, HLSL ColorTextEdit, and inspector panels. |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `frames=12 tiles=48 wait_all_ok=12 srw_reads=52 vprotect=OK`, `sha256=3899d69b8d5e1337` (identical to Wave 22). |
| `audio_decoders_probe.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=257.18ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-hle --quiet -j 2`: PASS (`987` unit + `16` + `8` + `7` + `8` + `8` + `1` + `4` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --quiet -j 2`: PASS (`200` unit + `11` + `2` + `6` + `4` + `1` + `2` + `1` + `2` passed, `0` failed, `2` ignored)
- Wave 23 test binary cache (`$HOME/.cache/al-test-apps-382/apps/w23`): `64M`
