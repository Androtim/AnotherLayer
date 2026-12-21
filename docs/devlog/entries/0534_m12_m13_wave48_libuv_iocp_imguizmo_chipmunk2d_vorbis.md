# Entry 0534: M12+M13 Wave 48 (libuv IOCP AcceptEx/ConnectEx echo, ImGuizmo DX11/DX12, Chipmunk2D GDI, nlohmann/json + fmt, libogg + libvorbis)

Date: 2026-12-21
Branch: `entry534-m12-m13-wave48-libuv-iocp-acceptex-imguizmo-chipmunk2d-vorbis` (base `3822184`)

## Summary

Wave 48 closed Wave 47's exact `libuv` TCP/IOCP follow-up (`AcceptEx`, `ConnectEx`, `GetAcceptExSockaddrs`, `DisconnectEx`, and overlapped IOCP loopback echo) so unmodified `libuv_harness.exe` now passes 100%, compiled and ran four additional established permissive C/C++ Win64 suites under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), diagnosed and fixed two additional real `al-hle` and `al-runtime` bugs uncovered by `fmtlib/fmt` and `nlohmann/json` (a missing `_pipe` CRT export and LLVM `libunwind` nested `STATUS_GCC_UNWIND` C++17 exception unwinding), visually inspected every captured GUI and graphics PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions post-fix:

- **Unmodified Wave 47 `libuv/libuv` 1.53.1-dev (MIT) Win64 harness (`libuv_harness.exe`)**:
  - Passed 100% end-to-end with zero source changes: `TCP_LISTEN 127.0.0.1:49152`, `TEST_TIMER oneshot=1 repeat=3 order=1222`, `TEST_ASYNC hits=4 sent=4`, `TEST_WORK done=8/8 xor_sum=0x58d241c8`, `TEST_FS mask=31/31`, `TEST_TCP echo_ok=3/3`, `TEST_LOOP_CLOSE rc=0`, `LIBUV_HARNESS_PASS` (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `wall=2133.24ms`).
- **Official `CedricGuillemet/ImGuizmo` (MIT, rev `5b473bc`) + Dear ImGui 1.91.9 (MIT) over BOTH D3D11 and D3D12**:
  - Built `imguizmo_dx11.exe` and `imguizmo_dx12.exe` with an 8x8 custom major/minor perspective grid, 4 rotated 3D cubes, RGB coordinate axes, `UNIVERSAL` transform gizmo, top-right `ViewManipulate` cube, and light-mode inspector panel showing decomposed translation, rotation, and scale.
  - Both exited cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `presented=10`, `1280x720`) and produced bit-for-bit identical captures (`sha256=4a840ac7dd3b4513`).
- **Official `slembcke/Chipmunk2D` 7.0.3 (MIT, rev `f2f3d66`)**:
  - Built `chipmunk_demo_gdi.exe` running a deterministic 180-tick rigid-body 2D physics simulation (`dt=1/60s`) with angled ramps, walls, a 15-box pyramid, 5 rolling spheres, 4 convex pentagons, a 3-link `cpPinJoint` pendulum, and a spring-mounted hexagon spinner (`cpDampedSpring` + `cpPivotJoint`), rendered through `cpSpaceDebugDraw` into a Win32 GDI DIB back buffer (`BitBlt`).
  - Two independent runs produced identical physics state and identical rendered pixels (`bodies=28 polygons=20 circles=8 segments=80 contacts=10 ke=257767.364 hash=0x16d8cb848e364ad9`, `sha256=f43fd063a87cd806`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=415.27ms` / `424.32ms`).
- **Official `nlohmann/json` 3.12.0 (MIT, rev `8b44d8c`) + `fmtlib/fmt` 12.2.2 (MIT, rev `0dc5299`)**:
  - Built `json_fmt_harness.exe` (with `-DJSON_NO_SIMD=1` for Zig's Windows target) exercising nested JSON parsing and roundtrips, UTF-8 escapes, 64-bit signed integers, JSON Pointer read/write, RFC 6902 JSON Patch diff/patch, RFC 7396 Merge Patch, `fmt::format` positional/radix/alignment/Dragonbox double/`fmt::join`/`fmt::chrono`/`fmt::memory_buffer`, and real C++17 exceptions (`json::parse_error`, `json::type_error`, `json::out_of_range`, `fmt::format_error`).
  - After fixing the two real bugs below (`_pipe` and LLVM `libunwind` `STATUS_GCC_UNWIND` unwinding), all 21/21 checks passed (`JSON_FMT_SUMMARY json=3.12.0 fmt=120202 checks=21 fail=0 hash=0x18bf60cc132aca12`, `JSON_FMT_PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=187.36ms`).
  - Companion 25-line C++17 EH repro (`test_cxx_eh.exe`) confirmed RAII destructor execution and exception catch (`1. throwing`, `2. dtor ran`, `3. caught: boom`, `exit_code=0`, `hle_errors=0`, `wall=67.31ms`).
- **Official `xiph/ogg` (BSD-3, rev `06a5e02`) + `xiph/vorbis` 1.3.7 (BSD-3, rev `1b75110`)**:
  - Built `ogg_vorbis_roundtrip.exe` synthesizing 1.5 seconds of 44.1 kHz stereo multi-tone and swept-chord PCM, encoding to `wave48_roundtrip.ogg` via `vorbis_encode_init_vbr`, decoding back via raw `libogg` + `libvorbis`, and verifying exact sample count, peak, RMS energy ratio, and SNR.
  - Passed cleanly (`ogg_bytes=11938 ratio=22.16x orig_frames=66150 dec_frames=66150 rate=44100 ch=2 peak=0.810/0.817 rms_ratio=1.00697 snr_db=38.77`, `VORBIS_ROUNDTRIP_PASS`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=123.89ms`).

## Real Bugs Found and Fixed

1. **Missing `WSAIoctl(SIO_GET_EXTENSION_FUNCTION_POINTER)` and overlapped IOCP socket completions (`crates/al-hle/src/winsock_sandbox.rs`, `crates/al-hle/src/win64_os_ext/uv_ext.rs`, `crates/al-runtime/src/linux64_exec.rs`)**
   - Symptom: Unmodified `libuv_harness.exe` stopped at `uv_listen` (`WSAEAFNOSUPPORT` / `-4089`) because `ws2_32.dll!WSAIoctl` did not dispatch Winsock2 extension function pointers (`AcceptEx`, `ConnectEx`, `GetAcceptExSockaddrs`, `DisconnectEx`) or post asynchronous overlapped socket completions to IOCP.
   - Fix:
     - In `winsock_sandbox.rs`: tracked `peer_socket` and `pending_listener` on loopback connections, added `has_readable_or_eof` and non-blocking `try_pop_accept_into`, and returned a 628-byte `WSAPROTOCOL_INFOW` with `XP1_IFS_HANDLES` (`0x0002_0000`) for `SO_PROTOCOL_INFOW` (`0x2005`).
     - In `uv_ext.rs`: added `SIO_GET_EXTENSION_FUNCTION_POINTER` (`0xC800_0006`) for `WSAID_ACCEPTEX`, `WSAID_CONNECTEX`, `WSAID_GETACCEPTEXSOCKADDRS`, and `WSAID_DISCONNECTEX`, plus `SIO_TCP_INITIAL_RTO` (`0x9800_0011`); implemented `hle_ws2_accept_ex`, `hle_ws2_connect_ex`, `hle_ws2_get_accept_ex_sockaddrs`, and `hle_ws2_disconnect_ex`; added pending overlapped queues with post-insert re-checks (zero lost wakeups) for `AcceptEx` and `WSARecv` (including zero-byte readiness waits), completion-mode honoring (`FILE_SKIP_COMPLETION_PORT_ON_SUCCESS`), `WSASend` peer wakeups, cancel-on-close for preallocated accept sockets, and synced `WSAGetLastError`/`GetLastError` (`ERROR_IO_PENDING = 997`).
     - In `linux64_exec.rs`: added `uv_hook_post_iocp_completion` bridging to `complete_guest_overlapped_status`, wired `on_socket_connect_complete` / `notify_socket_readable` / `on_socket_closed` into `hle_ws2_connect`, `hle_ws2_send`, `hle_ws2_shutdown`, and `hle_ws2_closesocket`, and taught `hle_cancel_io_ex` to validate and cancel live Winsock socket handles.
   - Verification: Added headless-CI-safe unit tests `uv_ext_wsa_ioctl_extensions_acceptex_connectex_iocp_echo` (in `uv_ext.rs`) and `entry534_cancel_io_ex_and_pipe_symbol_lookup` (in `linux64_exec/tests.rs`), and confirmed unmodified `libuv_harness.exe` passes 100% (`echo_ok=3/3`, `LIBUV_HARNESS_PASS`).

2. **Missing `ucrtbase.dll` / `msvcrt.dll` `_pipe` export (`crates/al-hle/src/win64_os_ext/bgfx_wgpu_100.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Symptom: `json_fmt_harness.exe` (linking `fmtlib/fmt`'s `os.cc`) failed PE64 import resolution with `1 unique unresolved PE64 import(s) across 1 DLL(s): api-ms-win-crt-stdio-l1-1-0.dll!_pipe`.
   - Fix: Added `hle_crt_pipe` beside `hle_crt_open_osfhandle` in `bgfx_wgpu_100.rs` (creating paired handles through existing `godot_batch3.create_pipe`, wrapping both via `hle_crt_open_osfhandle`, closing on partial failure, and rejecting null `pfds` with `EINVAL`), classified `_pipe` in `win64_os_ext/mod.rs`, and registered `("msvcrt.dll", "_pipe")` and `("ucrtbase.dll", "_pipe")` in `symbol_table.rs`.
   - Verification: Extended `bgfx_msvcrt_fd_lock_time_ctype_int64_and_mb_wc_roundtrips` (holding `lock_global_os_ext_for_test()`) and asserted symbol resolution in `entry534_cancel_io_ex_and_pipe_symbol_lookup`.

3. **Nested LLVM `libunwind` `STATUS_GCC_UNWIND` C++17 exception transfer bug (`crates/al-runtime/src/linux64_exec.rs`)**
   - Symptom: `json_fmt_harness.exe` and the minimal `test_cxx_eh.exe` repro aborted with `libunwind: _GCC_specific_handler - Personality indicated exception handler in phase 2!` (`exit_code=3`) when throwing and catching C++17 exceptions across frames with RAII destructors.
   - Root cause:
     1. `hle_rtl_unwind_ex_inner` called `.take()` on `ACTIVE_RAISE_EXCEPTION_CONTEXT` during the first `RtlUnwindEx`, leaving nested collided `STATUS_GCC_UNWIND` (`0x2147_4343`) unwinds (which LLVM `libunwind` invokes with an uninitialized scratch `CONTEXT`) without a valid guest starting context.
     2. Outer `RtlUnwindEx` calls invoked from `_Unwind_Resume` did not preserve their starting guest context in TLS (`ACTIVE_UNWIND_START_CONTEXT`), so nested `STATUS_GCC_UNWIND` calls hit host Rust frames (`LeafFrame`) or stale stack bytes.
     3. `restore_win64_context_and_jump` did not restore `RDX` (`[rcx + 0x88]`, which carries the Itanium C++ EH selector from `ExceptionInformation[3]`), and `should_jump` was not gated on `report.target_reached`.
   - Fix: Kept `ACTIVE_RAISE_EXCEPTION_CONTEXT` alive across nested unwinds, added `ACTIVE_UNWIND_START_CONTEXT` (saved on outer `RtlUnwindEx` entry across all valid start paths and always preferred for incoming `STATUS_GCC_UNWIND`), cleared both TLS contexts before transferring control, gated jumping on `report.target_reached`, populated `ctx_addr + 0x88` from `ExceptionInformation[3]` on `STATUS_GCC_UNWIND`, and restored `RDX` via volatile `R10` in `restore_win64_context_and_jump`.
   - Verification: Both `test_cxx_eh.exe` (`2. dtor ran`, `3. caught: boom`, `exit_code=0`) and `json_fmt_harness.exe` (`checks=21 fail=0`, `JSON_FMT_PASS`, `exit_code=0`) passed cleanly.

## Scope & Files Changed

- `crates/al-hle/src/winsock_sandbox.rs`
- `crates/al-hle/src/win64_os_ext/uv_ext.rs`
- `crates/al-hle/src/win64_os_ext/bgfx_wgpu_100.rs`
- `crates/al-hle/src/win64_os_ext/mod.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`
- `crates/al-runtime/src/linux64_exec/tests.rs`
- `docs/devlog/entries/0534_m12_m13_wave48_libuv_iocp_imguizmo_chipmunk2d_vorbis.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 48 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- |
| `libuv_harness.exe` (unmodified W47) | libuv 1.53.1-dev IOCP TCP echo | console | `2133.24ms` | N/A | PASS (`echo_ok=3/3`, `fs=31/31`, `rc=0`, `hle_errors=0`) |
| `imguizmo_dx11.exe` | ImGuizmo + ImGui 1.91.9 D3D11 | `1280x720` | `523.38ms` | `4a840ac7dd3b4513` | PASS (`rc=0`, `hle_errors=0`, `presented=10`) |
| `imguizmo_dx12.exe` | ImGuizmo + ImGui 1.91.9 D3D12 | `1280x720` | `515.61ms` | `4a840ac7dd3b4513` | PASS (`rc=0`, bit-exact match vs D3D11) |
| `chipmunk_demo_gdi.exe` (run 1 & 2) | Chipmunk2D 7.0.3 C99 + Win32 GDI | `1120x680` | `415.27-424.32ms` | `f43fd063a87cd806` | PASS (deterministic `hash=0x16d8cb848e364ad9`) |
| `json_fmt_harness.exe` | nlohmann/json 3.12.0 + fmt 12.2.2 C++17 | console | `187.36ms` | N/A | PASS (`checks=21 fail=0`, `rc=0`, `hle_errors=0`) |
| `test_cxx_eh.exe` | LLVM libunwind C++17 EH + RAII repro | console | `67.31ms` | N/A | PASS (`dtor ran`, `caught: boom`, `rc=0`) |
| `ogg_vorbis_roundtrip.exe` | xiph/ogg + xiph/vorbis 1.3.7 C | console | `123.89ms` | N/A | PASS (`22.16x`, `rms_ratio=1.00697`, `snr_db=38.77`) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-47). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-47). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=484.32ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-47). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-47). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=733.23ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-47). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=702.51ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-47). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=416.73ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-47). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=716.80ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-47). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=849.99ms`, `sha256=e8e0260be7ea6c14` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=323.27ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1025` passed, `0` failed, `1` ignored)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-runtime --lib -j 2 entry530_create_io_completion_port_accepts_live_winsock_socket`: PASS (`1 passed`)
- `cargo test -p al-runtime --lib -j 2 entry534_cancel_io_ex_and_pipe_symbol_lookup`: PASS (`1 passed`)
- Wave 48 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w48`): `486M`
- Disk usage: WSL `/` `89G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.7G` free)
