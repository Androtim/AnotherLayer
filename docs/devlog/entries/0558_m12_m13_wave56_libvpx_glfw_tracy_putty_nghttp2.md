# Entry 0558: Wave 56 Battle-Tested C/C++ Compatibility (libvpx VP9, GLFW OpenGL 3.3 Core, Tracy C++20, PuTTY, nghttp2)

Date: 2026-12-22
Branch: `entry558-m12-m13-wave56-libvpx-glfw-tracy-putty-nghttp2` (base `db2b37f`)

## Summary

Wave 56 cross-compiled and tested five established, permissive open-source C/C++ Win64 programs under `al-run --exec` in WSL (CPU-only Lavapipe Vulkan 1.4 on Wayland):

- `webmproject/libvpx` (BSD-3) encoding and decoding an 8-frame 640x360 VP9 video stream (`VPX_IMG_FMT_I420`), converting planar YUV420 to BGRA, verifying Y-PSNR, and drawing decoded frames into a Win32 GDI window via `StretchDIBits`
- `glfw/glfw` 3.4 (Zlib) opening a Win32 + WGL OpenGL 3.3 Core programmable-pipeline context (`4.5 (Core Profile) Mesa 26.0.8`) and drawing a depth-tested 3D scene with VAOs/VBOs/EBOs, GLSL 330 core shaders, and Blinn-Phong lighting
- `wolfpld/tracy` (BSD-3) compiling official `TracyClient.cpp` with C++20 (`-std=c++20 -DTRACY_ENABLE -DTRACY_NO_BROADCAST`), running 4 worker threads through 512 instrumented zones, verifying `QueryPerformanceCounter` timing, and round-tripping Tracy's bundled LZ4 compressor
- Official `PuTTY` (MIT) 64-bit Win32 GUI binaries (`putty.exe` and the companion `PuTTY Key Generator` dialog `puttygen.exe`) from the cached official Windows release
- `nghttp2/nghttp2` (MIT) testing standalone HPACK header compression/decompression and an in-memory HTTP/2 client/server session exchanging SETTINGS, WINDOW_UPDATE, PING/ACK, HEADERS, and DATA frames across 3 multiplexed streams

Testing official `wolfpld/tracy` surfaced 9 missing Win64 imports (`ADVAPI32.dll` ETW ANSI trace APIs and `KERNEL32.dll` `K32*` PSAPI helpers). All 9 were added cleanly as sandboxed, zero-escape pure-Rust handlers in `crates/al-hle/src/win64_os_ext/gui_apps_batch12.rs` and registered in `crates/al-runtime/src/linux64_exec/symbol_table.rs` with a headless-CI-safe unit test. All 10 standard desktop and audio regressions were re-verified against the rebuilt `al-run`.

## Wave 56 Results

All new repos were cloned and cross-compiled with `zig cc` / `zig c++` 0.15.2 (`-target x86_64-windows-gnu`) strictly under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w56/`. Cached `glfw-3.4.bin.WIN64` and official `PuTTY` binaries were reused from the existing WSL cache.

| App (Upstream Commit / Version) | License | Backend / Stack | Result | Capture SHA-256 | Notes |
|---|---|---|---|---|---|
| `libvpx_vp9_viewer.exe` (`webmproject/libvpx` `98963eb`, VP9 v1.17.0) | BSD-3 | Win32 GDI (`StretchDIBits`) + full static `libvpx.a` (`generic-gnu`) | PASS (`exit_code=0`, 8/8 frames) | `0efb1914bc1e4c6e` | 640x360 VP9 (`17687` bytes, Y-PSNR `48.58` dB); `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`, `wall=399.00ms` |
| `glfw_gl33_scene.exe` (`glfw/glfw` 3.4) | Zlib | Win32 + WGL OpenGL 3.3 Core | PASS (6/6 frames rendered, `gl_error=0`) | `78339a653c221e77` | `4.5 (Core Profile) Mesa 26.0.8`; `hle_errors=0`, `live_com_leaked=0`, `wall=678.83ms` (exited 5 only because `--max-frames 6` stopped before loop target 8) |
| `tracy_profiler_test.exe` (`wolfpld/tracy` `50bf0d9`) | BSD-3 | Win64 console (C++20 `TracyClient.cpp` + LZ4) | PASS workload (`512/512` zones, LZ4 OK, QPC OK) | n/a | After adding 9 missing exports: `imports=201 (hle=34 host=164 unresolved=0)`, `hle_errors=0`, `live_com_leaked=0`; exited 0 cleanly on 1/3 direct runs (`wall=273.19ms`) and 5/5 `gdb` runs, with an intermittent `SIGSEGV` during Tracy background worker thread teardown on 2/3 fast direct runs |
| `putty.exe` / `puttygen.exe` (official `PuTTY` Win64) | MIT | Native Win32 GUI (`USER32`/`GDI32`/`COMCTL32`) | PASS launch (`0` unresolved, `0` HLE errors) | `e55cf8174e248cab` (`putty.exe`), `e5a9c4f2b845c703` (`puttygen.exe`) | `putty.exe`: `exit_code=0`, `348` imports (`0` unresolved), `hle_calls=12579`, `wall=378.28ms`; `puttygen.exe`: `186` imports (`0` unresolved), `hle_calls=2184`, `wall=184.62ms`, rendered full native Win32 dialog |
| `nghttp2_test.exe` (`nghttp2/nghttp2` `9abd276`) | MIT | Win64 console (C, 26 `libnghttp2` files) | PASS (`exit_code=0`) | n/a | HPACK 6 headers (`113` -> `63` bytes, `1.79x`), 3 multiplexed HTTP/2 streams, `SETTINGS`, `WINDOW_UPDATE`, `PING ACK`, `31` payload bytes; `hle_errors=0`, `unresolved=0`, `wall=161.26ms` |

### Visual Inspection Notes

All graphical captures were inspected directly:

- `libvpx_vp9_viewer.png` shows the decoded 640x360 VP9 frame with 8 sharp vertical color bars, a smooth blue-green-red gradient strip with the white-bordered orange box, a crisp checkerboard strip, and a dark bottom banner reading `libvpx VP9 640x360 | Decoded 8/8 frames | 17687 bytes | Y-PSNR 48.6 dB | GDI StretchDIBits`.
- `glfw_gl33_scene.png` shows the lit OpenGL 3.3 Core 3D scene cleanly depth-sorted: a dark slate floor slab, a coral rotated hero cube in front of a teal pillar, and an amber-gold cube in the foreground with smooth Blinn-Phong face shading.
- `puttygen.png` shows the full native Win32 `PuTTY Key Generator` dialog with crisp GroupBoxes (`Key`, `Actions`, `Parameters`), beveled buttons (`Generate`, `Load`, `Save public key`, `Save private key`), radio buttons (`RSA`, `DSA`, `ECDSA`, `EdDSA`, `SSH-1 (RSA)`), the `2048` bit-length edit box, and standard window caption buttons.
- `putty.png` showed a black terminal canvas with a green cursor block because `putty.exe` immediately attempted a socket connection in this run and raised a modal `PuTTY Fatal Error: Network error: Socket is not connected` message box (logged cleanly via `[AnotherLayer MessageBoxA]`).

## Runtime & HLE Fixes

Running official `wolfpld/tracy` (`TracyClient.cpp`) reported 9 unresolved PE64 imports across `ADVAPI32.dll` and `KERNEL32.dll`:

- `crates/al-hle/src/win64_os_ext/gui_apps_batch12.rs`:
  - Added sandboxed ANSI ETW session APIs matching the existing wide-char handlers: `advapi32.dll!StartTraceA`, `ControlTraceA`, `OpenTraceA`, `TraceSetInformation`, and `EnumerateTraceGuidsEx` (all deny host trace access safely, zeroing `return_length` when valid).
  - Added sandboxed PSAPI helpers under `kernel32.dll` / `kernelbase.dll`: `K32EnumDeviceDrivers` (reports zero host kernel drivers cleanly), `K32GetDeviceDriverBaseNameA`, `K32GetDeviceDriverFileNameA`, and `K32GetProcessImageFileNameA` (bounded ANSI copy of current executable path with null-termination and `ERROR_INSUFFICIENT_BUFFER` / `ERROR_INVALID_HANDLE` guards).
  - Added headless-CI-safe unit test `entry558_tracy_etw_ansi_and_k32_psapi_exports` holding `lock_global_os_ext_for_test()`.
- `crates/al-runtime/src/linux64_exec/symbol_table.rs`:
  - Registered all 9 exports in the pre-emit HLE catalog alongside the existing `gui_apps_batch12` entries.

No changes were made to `Cargo.toml` or `Cargo.lock` (0 external crates).

### Open Follow-Up Note

`tracy_profiler_test.exe` completes all workload assertions on every run, and exits cleanly under `gdb` (5/5) and on 1/3 direct runs, but intermittently hits a `SIGSEGV` during shutdown after `main()` returns on 2/3 fast direct runs. This looks like a teardown race between Tracy's background worker thread (calling `dbghelp.dll` / `advapi32.dll`) and process exit. Tracking this for a focused exit-synchronization follow-up.

## Standard 10 Desktop & Audio Regressions

Re-ran using the rebuilt `/mnt/d/AnotherLayer-cache/target-wsl/debug/al-run`:

| App | Status | Capture SHA-256 | Key Output |
|---|---|---|---|
| `7zFM` | rc=124 (expected GUI loop) | `a33a16ffb6d066dc` | Bit-exact match with Wave 55 |
| `Notepad3` | rc=124 (expected GUI loop) | `1039bcb503800e46` | Bit-exact match with Wave 55 |
| `CactusViewer` | rc=0 (`exit_code=0`) | `1dd7182b09092002` | Bit-exact match; `hle_errors=0`, `blits=4`, `quad_fallbacks=0` |
| `sqlite3_win32_browser` | rc=124 (expected GUI loop) | `b1f17f4868905aec` | Bit-exact match; `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | rc=0 (`exit_code=0`) | `afacc6e5f831f0f8` | Bit-exact match; `hle_errors=0`, `live_com_leaked=0` |
| `d3d12_imgui_workstation` | rc=0 (`exit_code=0`) | `df4839aa9cb1db58` | Bit-exact match; `hle_errors=0`, `blits=14`, `live_com_leaked=0` |
| `d3d12_mesh_shader_scene` | rc=0 (`exit_code=0`) | `4ec3ecd37ed86011` | Bit-exact match; `hle_errors=0`, `blits=6`, `live_com_leaked=0` |
| `d3d12_dxr_pipeline_scene` | rc=0 (`exit_code=0`) | `3556f49e175bcc01` | Bit-exact match; `hle_errors=0`, `blits=4`, `live_com_leaked=0` |
| `zig_mt_workstation` | rc=0 (`exit_code=0`) | `6d473182b189fe05` | `hle_errors=0`, `live_com_leaked=0`, `wall=790.10ms` |
| `audio_decoders_probe` | rc=0 (`exit_code=0`) | n/a | `SUMMARY: xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `live_com_leaked=0` |

## Verification

WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`):
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 01s`)
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.04s`)
- `cargo test -p al-hle --lib -q`: PASS (`1030 passed; 0 failed; 1 ignored`, `11.32s`, 0 SIGSEGVs)

Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`, `1.98.1-x86_64-pc-windows-gnu`):
- `cargo run -p xtask -- policy`: PASS (`1133 files scanned`)
- `cargo run -p xtask -- devlog-check`: PASS (`48 progress/trace files validated`)
