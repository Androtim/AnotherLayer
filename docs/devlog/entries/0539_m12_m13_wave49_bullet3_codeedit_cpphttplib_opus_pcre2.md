# Entry 0539: M12+M13 Wave 49 (Bullet3 GDI, ImGuiColorTextEdit DX11/DX12, cpp-httplib, Opus, PCRE2)

Date: 2026-12-21
Branch: `entry539-m12-m13-wave49-bullet3-imgui-codeedit-cpphttplib-opus-pcre2` (base `763bd90`)

## Summary

Wave 49 built and verified five additional established, permissive C/C++ Win64 suites under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), caught and fixed three real unresolved PE64 imports uncovered by `yhirose/cpp-httplib` (`KERNEL32.dll!CreateFileMappingFromApp`, `KERNEL32.dll!MapViewOfFileFromApp`, and `WS2_32.dll!WSAAccept` including condition-callback dispatch), visually inspected every captured GUI and graphics PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions:

- **Official `bulletphysics/bullet3` (Zlib, rev `d3afe76`)**:
  - Compiled 120 Bullet3 C++ sources (`LinearMath` + `BulletCollision` + `BulletDynamics`) into `bullet3_demo_gdi.exe`, running a deterministic 150-step (`dt=1/60s`) 3D rigid-body simulation with a static floor slab, tilted ramp, 20-box 4-layer tapered stack, 3 rolling spheres, 2 upright cylinders, and 6 `ClosestRayResultCallback` raycasts rendered into a Win32 GDI 3D viewport (`1280x720`, depth-sorted flat shading, raycast hit markers, RGB axes, and legend/status bars).
  - Two independent runs produced identical physics state and identical rendered pixels (`version=326 steps=150 bodies=25 contacts=156 ray_hits=6/6 quads=100 spheres=3 ke=58.8477 hash=0xfd98692738c58b31`, `sha256=29313009eb299e75`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=790.58ms` / `828.73ms`).
- **Official `BalazsJako/ImGuiColorTextEdit` (MIT, rev `ca2f9f1`) + Dear ImGui 1.91.9 (MIT) over BOTH D3D11 and D3D12**:
  - Built `codeedit_dx11.exe` and `codeedit_dx12.exe` (`1280x720`) featuring a live `FindFirstFileA` sandbox explorer, split C++17 and HLSL `TextEditor` panes with light palette syntax highlighting, line numbers, 4 breakpoints, 2 warning/note error markers, and a bottom diagnostics pane loaded from real files in `sandbox/`.
  - Both exited cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `presented=10`) and produced bit-for-bit identical D3D11 vs D3D12 captures (`sha256=2b9ace0bdf1280cb`). Visual inspection confirmed clean syntax coloring, readable sidebar spacing (`1016 B` column gap), and accurate line-23 narrowing warning highlighting.
- **Official `yhirose/cpp-httplib` (MIT, rev `3b6db5b`)**:
  - Built `cpp_httplib_test.exe` exercising a multithreaded C++17 loopback HTTP/1.1 server and client on `127.0.0.1` (`port=49152`): `GET /health` with custom headers, `POST /echo` JSON echo, `GET /chunked` streamed transfer reassembly, `GET /missing` 404 body handling, 20 concurrent client requests across 4 worker threads, and clean `svr.stop()` shutdown.
  - Initially failed import resolution on 3 missing Win64 exports (`CreateFileMappingFromApp`, `MapViewOfFileFromApp`, `WSAAccept`). After adding all three handlers in `al-hle` and `al-runtime`, all 12/12 assertions and 20/20 concurrent requests passed (`HTTPLIB_STATS port=49152 checks=12 fail=0 concurrent_ok=20/20 server_reqs=23 chunk_hash=0xe194bbe7eef0cb1a`, `HTTPLIB_PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=165.71ms`).
- **Official `xiph/opus` (BSD-3, rev `02ba31e`)**:
  - Compiled 140 Opus C sources into `opus_roundtrip.exe`, running 75-frame (1.5 s) 48 kHz stereo `opus_encode_float` / `opus_decode_float` roundtrips plus a packet-loss concealment decode check (`plc=960`) in both `OPUS_APPLICATION_AUDIO` (96 kbps) and `OPUS_APPLICATION_VOIP` (48 kbps).
  - Passed cleanly (`AUDIO`: `frames=75/75 lookahead=312 best_lag=312 bytes=18315 ratio=15.72x rms_ratio=0.99996 snr_db=33.81 plc=960 ok=1`; `VOIP`: `frames=75/75 lookahead=312 best_lag=309 bytes=9041 ratio=31.85x rms_ratio=0.99553 snr_db=10.93 plc=960 ok=1`; `OPUS_PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=142.86ms`).
  - Note: Initial lag-fixed subtraction at `312` samples gave `9.22 dB` for `VOIP` because SILK group delay shifts high tones slightly around the reported lookahead; searching a small `+/-32` sample window found `best_lag=309` (`10.93 dB`) while `AUDIO` peaked squarely at `best_lag=312` (`33.81 dB`).
- **Official `PCRE2Project/pcre2` (BSD-3, rev `baaa1ad`)**:
  - Built `pcre2_conformance.exe` (8-bit static `PCRE2` `10.51-DEV 2027-02-28`) covering UTF-8 `PCRE2_UTF | PCRE2_UCP` Unicode property matching (Latin, Greek, CJK), named capture groups, positive/negative lookahead and lookbehind, backreferences, non-match handling, and global named-backreference `pcre2_substitute`.
  - Passed cleanly (`PCRE2_STATS version=10.51-DEV 2027-02-28 checks=20 fail=0`, `PCRE2_PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=90.88ms`).

## Real Bugs Found and Fixed

1. **Missing `KERNEL32.dll!CreateFileMappingFromApp`, `KERNEL32.dll!MapViewOfFileFromApp`, and `WS2_32.dll!WSAAccept` exports (`crates/al-hle/src/resolver.rs`, `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Symptom: `cpp_httplib_test.exe` failed PE64 import resolution with `3 unique unresolved PE64 import(s) across 2 DLL(s): KERNEL32.dll!CreateFileMappingFromApp, KERNEL32.dll!MapViewOfFileFromApp, WS2_32.dll!WSAAccept`.
   - Fix:
     - Classified `CreateFileMappingFromApp`, `MapViewOfFileFromApp`, and `WSAAccept` in `crates/al-hle/src/resolver.rs`.
     - Added `hle_create_file_mapping_from_app` (forwarding 64-bit `maximum_size` directly to `hle_create_file_mapping2`) and `hle_map_view_of_file_from_app` (mapping `FILE_MAP_WRITE` / `FILE_MAP_EXECUTE` / read-only protection flags and forwarding 64-bit `file_offset` to `hle_map_view_of_file3`) in `crates/al-runtime/src/linux64_exec.rs`.
     - Added `WsaBufEntry539` and `hle_ws2_wsa_accept_entry539` in `crates/al-runtime/src/linux64_exec/symbol_table.rs`: delegates to `hle_ws2_accept_entry336` when `lpfn_condition` is null, and when non-null invokes the guest `LPCONDITIONPROC` with caller `WSABUF` (using stack scratch if the caller omitted `addr`/`len`), returning the socket on `CF_ACCEPT` (`0`) or closing it and setting `WSAECONNREFUSED` (`10061`) on `CF_REJECT` (`1`) / `WSATRY_AGAIN` (`11002`) on `CF_DEFER` (`2`).
     - Registered all three symbols in both the dispatch match and `PRE_EMIT_HLE_CATALOG` in `symbol_table.rs`.
   - Verification: Added headless-CI-safe unit test `entry539_from_app_mapping_and_wsa_accept` in `crates/al-runtime/src/linux64_exec/tests.rs` (testing symbol resolution, `CreateFileMappingFromApp` + `MapViewOfFileFromApp` write/read/unmap roundtrip, invalid-handle rejection, and `WSAAccept` loopback with null, `CF_REJECT`, and `CF_ACCEPT` callbacks), and confirmed `cpp_httplib_test.exe` passes 100% (`checks=12 fail=0 concurrent_ok=20/20`, `HTTPLIB_PASS`).

## Scope & Files Changed

- `crates/al-hle/src/resolver.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`
- `crates/al-runtime/src/linux64_exec/tests.rs`
- `docs/devlog/entries/0539_m12_m13_wave49_bullet3_codeedit_cpphttplib_opus_pcre2.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 49 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- |
| `bullet3_demo_gdi.exe` (run 1 & 2) | Bullet3 (`d3afe76`, Zlib) C++ + Win32 GDI | `1280x720` | `790.58-828.73ms` | `29313009eb299e75` | PASS (deterministic `hash=0xfd98692738c58b31`, `ray_hits=6/6`) |
| `codeedit_dx11.exe` | ImGuiColorTextEdit + ImGui 1.91.9 D3D11 | `1280x720` | `591.39ms` | `2b9ace0bdf1280cb` | PASS (`rc=0`, `hle_errors=0`, `presented=10`) |
| `codeedit_dx12.exe` | ImGuiColorTextEdit + ImGui 1.91.9 D3D12 | `1280x720` | `575.88ms` | `2b9ace0bdf1280cb` | PASS (`rc=0`, bit-exact match vs D3D11) |
| `cpp_httplib_test.exe` | yhirose/cpp-httplib (`3b6db5b`, MIT) C++17 | console | `165.71ms` | N/A | PASS (`checks=12 fail=0`, `concurrent_ok=20/20`, `rc=0`) |
| `opus_roundtrip.exe` | xiph/opus (`02ba31e`, BSD-3) C | console | `142.86ms` | N/A | PASS (`AUDIO=33.81dB`, `VOIP=10.93dB`, `plc=960`, `rc=0`) |
| `pcre2_conformance.exe` | PCRE2 (`baaa1ad`, BSD-3) C | console | `90.88ms` | N/A | PASS (`checks=20 fail=0`, `rc=0`) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-48). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-48). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=469.19ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-48). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-48). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=465.71ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-48). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=573.46ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-48). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=247.76ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-48). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=457.64ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-48). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=541.14ms`, `sha256=0ab55a1965394305` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=306.98ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1025` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-runtime --lib -j 2 entry539_from_app_mapping_and_wsa_accept`: PASS (`1 passed`)
- Wave 49 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w49`): `1.8G`
- Disk usage: WSL `/` `89G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.7G` free)
