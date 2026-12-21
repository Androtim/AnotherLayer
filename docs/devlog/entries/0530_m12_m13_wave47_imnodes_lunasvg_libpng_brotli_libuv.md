# Entry 0530: M12+M13 Wave 47 (imnodes DX11/DX12, LunaSVG 3.5 + PlutoVG, libpng + QOI, brotli 1.2.0, libuv 1.53.1-dev)

Date: 2026-12-21
Branch: `entry530-m12-m13-wave47-imnodes-lunasvg-libpng-brotli-libuv` (base `c0fdca9`)

## Summary

Wave 47 compiled and ran five established, permissive open-source C/C++ desktop GUI, SVG vector rasterization, image codec, compression, and async I/O suites under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland), diagnosed and fixed three real `al-hle` and `al-runtime` bugs uncovered by unmodified `libuv/libuv` with headless-CI-safe unit tests, visually inspected every captured GUI and graphics PNG via `read_file`, and re-verified 10/10 standard desktop and audio regressions post-fix:

- **Official `Nelarius/imnodes` (MIT, rev `2d0c280`) + Dear ImGui 1.91.9 (MIT) over BOTH D3D11 and D3D12**:
  - Built `imnodes_dx11.exe` and `imnodes_dx12.exe` with a 6-node color/material graph editor (`UV / Time Source`, `Sine Wave`, `Cosine Wave`, `Mix / Blend`, `Color Ramp`, `Material Output`), 8 colored Bezier links, circle/triangle/quad pin shapes, pre-selected nodes and link, live preview swatch with gradient ramp bar, and bottom-right minimap.
  - Both exited cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, `presented=10`, `1280x720`, `921,600/921,600` non-black px) and produced bit-for-bit identical captures (`sha256=50a842b0e8eee9a4`).
- **Official `sammycage/lunasvg` 3.5.0 (MIT, rev `470e78e`) + `sammycage/plutovg` 1.3.3 (MIT, rev `557a818`)**:
  - Built `lunasvg_viewer.exe` rendering a 6-card SVG 1.1/2.0 gallery (linear/radial gradients with `clipPath`, cubic/quadratic Beziers with dashes and markers, `<defs>`/`<use>`/`<mask>` cutouts, area chart polyline, gradient SVG `<text>` using bundled Apache-2.0 Roboto TTF faces, and pie arcs with `fill-rule="evenodd"` star cutout) plus an on-disk `sample_disk.svg` load check (`LUNASVG_DISK_OK 180x110`) into a Win32 GDI DIB back buffer (`BitBlt`).
  - Exited cleanly (`exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `font_reg=1 font_bold=1`, `cards=6`, `79,080/79,200` non-empty px per card, `checksum=1214278910`, `sha256=74759a7f1f82d909`).
- **Official `pnggroup/libpng` 1.8.0.git (PNG Reference Library License v2, rev `cd08bc1`) + `phoboslab/qoi` (MIT, rev `ffb2d2c`)**:
  - Unmodified `pngtest.exe` passed against upstream `pngtest.png` (`PASS (9782 zero samples)`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=1033.22ms`).
  - `png_qoi_codec.exe` ran RGBA, Adam7 interlaced RGBA, RGB roundtrips, single-byte IDAT corruption CRC rejection (`corrupted_rc=-2`), and QOI RGBA/RGB roundtrips (`PNG_QOI_CODEC_SUMMARY libpng=1.8.0.git fail=0`, exact pixel parity `qoi_rgba==png_rgba` and `qoi_rgb==png_rgb`).
  - `png_qoi_viewer.exe` decoded `test_rgba.png` and `test_rgba.qoi` side-by-side over an alpha checkerboard in Win32 GDI with a diff panel confirming `diff_px=0` (`0 MISMATCHES`, `1060x360`, `sha256=001c90583b387521`).
- **Official `google/brotli` 1.2.0 (MIT, rev `717514a`) Win64 CLI (`brotli.exe`)**:
  - Verified `-V` (`brotli 1.2.0`), `-q 1`, `-q 6`, and `-q 11` compress, `--test`, and `-d` decompress on a deterministic `514,001`-byte mixed payload with exact `cmp -s` matches (`36,541 B` at `-q 1`, `27,339 B` at `-q 6`, `19,279 B` at `-q 11`; all `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`).
- **Official `libuv/libuv` 1.53.1-dev (MIT, rev `a60e2b5`) Win64 harness (`libuv_harness.exe`)**:
  - Built unmodified Win32 `libuv` C sources exercising `uv_timer_t`, `uv_async_t` cross-thread wakeups, `uv_work_t` threadpool jobs, `uv_fs_*` async file I/O, and loopback `uv_tcp_t` setup.
  - After fixing the three real `al-hle` and `al-runtime` bugs below, `uv_timer_t` (`oneshot=1 repeat=3 order=1222`), `uv_async_t` (`hits=4 sent=4`), `uv_work_t` (`done=8/8 xor_sum=0x58d241c8`), `uv_fs_*` (`mask=31/31`), `uv_tcp_bind` (`0`, ephemeral port `49152`), and `uv_loop_close` (`rc=0`) all passed cleanly with `hle_errors=0` and `live_com_leaked=0`.
  - A diagnostic loopback check (`libuv_diag.exe`) also confirmed synchronous Winsock TCP echo passes end-to-end (`port=49153 rc_conn=0 tx=18 rx1=18 tx2=18 rx2=18 match=1`).
  - Documented follow-up gap: `uv_listen` stops at `WSAEAFNOSUPPORT` (`-4089`) because `ws2_32.dll!WSAIoctl` in `crates/al-hle/src/win64_os_ext/uv_ext.rs` does not yet handle `SIO_GET_EXTENSION_FUNCTION_POINTER` (`WSAID_ACCEPTEX`, `WSAID_CONNECTEX`, `WSAID_GETACCEPTEXSOCKADDRS`) or dispatch asynchronous overlapped socket completions to IOCP.

## Real Bugs Found and Fixed

1. **Missing `ucrtbase.dll` / `msvcrt.dll` `_wcsrev` export (`crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Symptom: `libuv_harness.exe` failed PE64 import loading with `1 unique unresolved PE64 import(s) across 1 DLL(s): api-ms-win-crt-string-l1-1-0.dll!_wcsrev`.
   - Fix: Added `hle_wcsrev` beside `hle_strrev` in `gui_apps_ext.rs` (handling null pointers, empty strings, odd/even lengths, and `MAX_CSTR_LEN` bounds), wired `("msvcrt.dll" | "ucrtbase.dll", "_wcsrev")`, and registered both entries in `symbol_table.rs`.
   - Verification: Added assertions in `gui_apps_ext::tests` (updating expected export count `79 -> 81`) and confirmed `libuv_harness.exe` loaded with `unresolved=0`.

2. **Missing `FileAllInformation` (class `18`) in `ntdll.dll!NtQueryInformationFile` (`crates/al-hle/src/win64_os_ext/godot_batch4.rs`)**
   - Symptom: `libuv`'s `uv_fs_fstat` failed with `UV_ENOENT` (`-4058`), leaving `TEST_FS mask=27/31`.
   - Root cause: `fs__stat_handle` calls `NtQueryInformationFile(..., FileAllInformation)` (class `18`), which fell through to `NTSTATUS_NOT_IMPLEMENTED`.
   - Fix: Implemented `FILE_ALL_INFORMATION` (`18`) writing the Windows x64 layout (Basic 40B, Standard 24B, Internal 8B, Ea 4B, Access 4B, Position 8B, Mode 4B, Alignment 4B, NameLength 4B) and returning `io_status_block = [0, 100]` (`STATUS_INFO_LENGTH_MISMATCH` if `length < 100`).
   - Verification: Extended `godot_batch4::tests::ole32_initialize_drag_drop_release_stg_medium_and_nt_query_info` (headless-CI-safe synthetic metadata) and re-ran `libuv_harness.exe`: `fstat_rc=0 st_size=10 st_mode=0100666` and `TEST_FS mask=31/31`.

3. **`CreateIoCompletionPort` rejected live Winsock socket handles (`crates/al-runtime/src/linux64_exec.rs`)**
   - Symptom: `uv_tcp_bind` failed with `UV_EBADF` (`-4083`) because `CreateIoCompletionPort((HANDLE)sock, loop->iocp, ...)` returned `NULL` with `GetLastError() = 6 (ERROR_INVALID_HANDLE)`.
   - Root cause: `hle_create_io_completion_port` only checked `env.files` and `env.named_pipes`, omitting `env.winsock`.
   - Fix: Added `|| env.winsock.socket_family(fh_u64).is_some()` to the handle validation check in `hle_create_io_completion_port`.
   - Verification: Added headless-CI-safe unit test `entry530_create_io_completion_port_accepts_live_winsock_socket` in `crates/al-runtime/src/linux64_exec/tests.rs` (verifies live socket association succeeds and invalid handles still return `ERROR_INVALID_HANDLE`) and re-ran `libuv_diag.exe` (`IOCP=0x50000001 err=0`, `uv_tcp_bind=0`, `getsockname=0 port=49152`).

## Scope & Files Changed

- `crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`
- `crates/al-hle/src/win64_os_ext/godot_batch4.rs`
- `crates/al-runtime/src/linux64_exec.rs`
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`
- `crates/al-runtime/src/linux64_exec/tests.rs`
- `docs/devlog/entries/0530_m12_m13_wave47_imnodes_lunasvg_libpng_brotli_libuv.md`

`crates/al-rhi/`, `crates/al-shader/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched. Zero external crates added.

## Wave 47 Live Verification (WSL CPU-Only / Lavapipe Vulkan 1.4 on Wayland)

| App | Backend / Stack | Size | Wall | Non-Black Px | Capture SHA-256 (16) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `imnodes_dx11.exe` | imnodes + ImGui 1.91.9 D3D11 | `1280x720` | `516.83ms` | `921,600/921,600` | `50a842b0e8eee9a4` | PASS (`rc=0`, `hle_errors=0`, `presented=10`) |
| `imnodes_dx12.exe` | imnodes + ImGui 1.91.9 D3D12 | `1280x720` | `512.60ms` | `921,600/921,600` | `50a842b0e8eee9a4` | PASS (`rc=0`, bit-exact match vs D3D11) |
| `lunasvg_viewer.exe` | LunaSVG 3.5.0 + PlutoVG 1.3.3 GDI | `1160x600` | `5751.22ms` | `696,000/696,000` | `74759a7f1f82d909` | PASS (`rc=0`, 6 cards + Roboto + disk SVG) |
| `pngtest.exe` | libpng 1.8.0.git official suite | console | `1033.22ms` | N/A | N/A | PASS (`9782 zero samples`) |
| `png_qoi_codec.exe` | libpng + QOI conformance | console | `1838.71ms` | N/A | N/A | PASS (`fail=0`, Adam7, CRC reject, parity) |
| `png_qoi_viewer.exe` | libpng + QOI Win32 GDI viewer | `1060x360` | `2832.26ms` | `381,600/381,600` | `001c90583b387521` | PASS (`rc=0`, `diff_px=0`, `0 MISMATCHES`) |
| `brotli.exe` (1.2.0) | MIT CLI (`-V`, `-q 1/6/11`, `--test`, `-d`) | console | `72.55-1265.31ms` | N/A | N/A | PASS (exact `514,001 B` roundtrips) |
| `libuv_harness.exe` | libuv 1.53.1-dev Win64 harness | console | `2124.64ms` | N/A | N/A | PARTIAL (`timer/async/work/fs 31/31/bind/close` PASS; `uv_listen=-4089` AcceptEx gap) |
| `libuv_diag.exe` | libuv TCP + sync Winsock echo | console | `75.36ms` | N/A | N/A | PASS (`winsock_echo match=1`, `IOCP err=0`) |

## Regression Re-Verification (Post-Fix, 10 Standard Wayland & Audio Apps)

| App | Status | Notes |
| --- | --- | --- |
| `7zFM.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `sha256=a33a16ffb6d066dc` (MATCH vs Waves 37-46). |
| `Notepad3.exe` (`np3_sample.txt`) | PASS | `AL_GDI_CAPTURE_PATH` run from `w11/`, `sha256=1039bcb503800e46` (MATCH vs Waves 37-46). |
| `CactusViewer.exe` (`--max-frames 3`) | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=17`, `wall=696.48ms`, `sha256=1dd7182b09092002` (MATCH vs Waves 37-46). |
| `sqlite3_win32_browser.exe` | PASS | `AL_GDI_CAPTURE_PATH`, `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2`, `sha256=b1f17f4868905aec` (MATCH vs Waves 37-46). |
| `comctl32_inspector.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=405.64ms`, `sha256=afacc6e5f831f0f8` (MATCH vs Waves 37-46). |
| `d3d12_imgui_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=555.45ms`, `sha256=df4839aa9cb1db58` (MATCH vs Waves 37-46). |
| `d3d12_mesh_shader_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=258.81ms`, `sha256=4ec3ecd37ed86011` (MATCH vs Waves 37-46). |
| `d3d12_dxr_pipeline_scene.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=502.16ms`, `sha256=3556f49e175bcc01` (MATCH vs Waves 37-46). |
| `zig_mt_workstation.exe` | PASS | `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `wall=659.04ms`, `sha256=36ccdf87c8482a5f` (visually inspected: clean 4-sphere scene at `frames=11 tiles=44 wait_all_ok=11 srw_reads=44`). |
| `audio_decoders_probe.exe` | PASS | Run from `w18/bin/`, `rc=0`, `hle_errors=0`, `live_com_leaked=0`, `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `wall=357.51ms`. |

## Checks Executed (WSL, `CARGO_TARGET_DIR=/home/androtim/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed`)
- `cargo test -p al-runtime --lib -j 2 entry530_create_io_completion_port_accepts_live_winsock_socket`: PASS (`1 passed`)
- `cargo test -p al-hle --lib -j 2 --quiet`: PASS (`1024` passed, `0` failed, `1` ignored)
- Wave 47 test cache (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w47`): `453M`
- Disk usage: WSL `/` `89G` used (`867G` free, `10%`); `D:\` `1.2T` free; `C:\` untouched (`2.8G` free)
