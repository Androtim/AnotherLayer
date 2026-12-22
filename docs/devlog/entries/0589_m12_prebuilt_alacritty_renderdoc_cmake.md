# Entry #589 - M12 Official Prebuilt Win64 Developer & GUI Apps: `Alacritty`, `RenderDoc`, and `CMake`

**Date:** 2026-12-22
**Branch:** `entry589-m12-prebuilt-alacritty-renderdoc-cmake` (from `5d4261b`)
**Scope:** Real unmodified official Win64 portable releases (zero recompilation) plus a general portable toolchain layout fix in `crates/al-runtime/`. Zero external crates added (`Cargo.toml` and `Cargo.lock` untouched).

## 1. Official Prebuilt Win64 Release Results (Wave 80)

All official portable archives were downloaded directly from upstream releases into `/mnt/d/AnotherLayer-cache/wsl-test-apps/w80/prebuilt/` and executed unmodified under `al-run --exec`:

| App | Release Archive | Stack / Structure | Exit | Relocs / SEH / TLS | Imports (`unresolved`) | `hle_calls` (`errors`) | `dyn_load` / `dyn_proc` | Wall | Key Verification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `alacritty/alacritty` (`Apache-2.0`) | `Alacritty-v0.17.0-portable.exe` (5.8 MB exe) | Rust MSVC + WGL OpenGL 3.3/4.5 + DirectWrite + ConPTY | `0` (`--version`, `--help`); live GUI initialized | `14686` / `12940` / 264 B + 1 cb | `281` (`0`) | `462` / `1580` / `8013` (`0`) | `0-8` / `1-8` | `1195.51ms` (`--version`), `1413.18ms` (`--help`) | Live window reached `Initialisation complete` in ~115ms: picked RGBA8 sRGB OpenGL 4.5 Core (`llvmpipe`), loaded `Consolas` via DirectWrite (`dwrite.dll=1`), filled glyph cache, computed `9x17` cell size (`756x374`, `22x84` PTY), initialized Windows ConPTY, and rendered crisp hollow white cursor (`alacritty_swap2.png`). Default bare `powershell` spawn is intentionally rejected by sandbox ConPTY policy (`hle.conpty_spawn_denied`). |
| `baldurk/renderdoc` (`MIT`) | `RenderDoc_1.47_64.zip` (`renderdoccmd.exe` + 27 MB `renderdoc.dll`) | MSVC C++ multi-DLL graphics debugger | `0` (`crt_exit`) on `version`, `--version`, `--help`, `convert --help` | `438` / `730` / none | `201` (`16` resolved from co-located `renderdoc.dll`) | `8045-9788` (`0`) | `2` / `5` | `530.57-564.88ms` | Co-located 27 MB `renderdoc.dll` loaded, ran `DllMain`, and emitted `OutputDebugStringW` logs registering Win32, D3D11, D3D9, AMD, NVAPI, D3D12, DXGI, EGL, OpenGL, WGL, and Vulkan hooks (`Replay application 'T:\renderdoccmd.exe' launched`). `wx_violations=0`, `live_com_leaked=0`. |
| `Kitware/CMake` (`BSD-3-Clause`) | `cmake-4.5.2-windows-x86_64.zip` (14.3 MB `cmake.exe` + `share/cmake-4.5/Modules`) | MSVC C++ CLI toolchain | `0` (`ExitProcess`) on `--version` and `-P test.cmake` | `23502` / `27308` / 5028 B + 0 cbs | `369` (`0`) | `7311` / `10239` (`0`) | `9` / `27` | `595.20ms` (`--version`), `489.98ms` (`-P`) | After the `detect_bin_layout_root` fix below, `CMAKE_ROOT` resolved cleanly with zero errors. Script `test.cmake` passed `file(WRITE/READ/GLOB)`, `list(SORT)`, `string(REGEX REPLACE)`, `math(EXPR)`, and `cmake_path`, printing `CMAKE_SCRIPT_OK` and exiting `0`. |

## 2. Root-Cause Bug Fix: Portable `<prefix>/{bin,share}` Layout Detection

On the initial run of `cmake.exe`, all script commands ran and printed `CMAKE_SCRIPT_OK`, but CMake emitted:

```text
CMake Error: Could not find CMAKE_ROOT !!!
Modules directory not found in
```

and exited `1` on `-P test.cmake`.

Root cause: `detect_bin_layout_root` in `crates/al-runtime/src/linux64_exec.rs` only recognized Go's `go.env` or `src`+`pkg` sibling directories under `<prefix>` when mounting `T:\` for `<prefix>/bin/<tool>.exe`. For standard portable `<prefix>/{bin,share}` toolchains (such as CMake, LLVM/Clang, MinGW, or Graphviz), `T:\` was mounted at `<prefix>/bin`, so `GetModuleFileNameW` returned `T:\cmake.exe` and CMake could not find `T:\share\cmake-4.5\Modules`.

Fix:
- **`crates/al-runtime/src/linux64_exec.rs`:** Extended `detect_bin_layout_root` to recognize `parent.components().count() >= 4 && parent.join("share").is_dir()`, matching the same path-depth safety guard used by `detect_sample_parent_layout_root`.
- **`crates/al-runtime/src/linux64_exec/tests.rs`:** Extended `linux64_detect_bin_layout_root_distinguishes_toolchain_roots` to cover the `<prefix>/{bin,share}` case.

## 3. Follow-Up Observations (Logged, Not Changed Here)

- **RenderDoc `renderdoccmd.exe` stdout:** `renderdoccmd.exe` exits `0` on all tested subcommands and runs the full `renderdoc.dll` hook registration, but its `std::cout` version/help text does not appear on host stdout because `msvcp140_ext::hle_streambuf_xsputn` / `hle_streambuf_sputn` (and `human_cpp_batch2::hle_sb_xsputn`) currently discard `_buf` and only return `count.max(0)`. Wiring guest `std::cout`/`std::cerr` streambuf writes to host stdout/stderr is a clean standalone follow-up.
- **Alacritty ConPTY:** Unmodified `alacritty.exe` runs its entire Win32 + WGL OpenGL 4.5 + DirectWrite + ConPTY initialization cleanly and renders the cursor cell (`alacritty_swap2.png`). Its default shell (`powershell`) is intentionally blocked by sandbox ConPTY policy (`hle.conpty_spawn_denied`). With a POSIX `/bin/sh` config override, Alacritty logs `Using Windows API for pseudoconsole` and `Initialisation complete`, though the marker-file check did not appear in this run; investigating why the ConPTY child command was not executed (without weakening sandbox policy) is a good follow-up.

## 4. Standard Regression Sweep (10 Apps)

| App | Exit | Capture `sha256` | Key Telemetry |
| --- | --- | --- | --- |
| `7zFM` | `124` (GDI timeout cap) | `a33a16ffb6d066dc` | Unchanged from Entry #588 |
| `Notepad3` | `124` (GDI timeout cap) | `1039bcb503800e46` | Unchanged from Entry #588 |
| `CactusViewer` | `0` | `1dd7182b09092002` | `hle_calls=6312`, `hle_errors=0`, `live_com_leaked=17`, `wall=646.73ms` |
| `sqlite3_win32_browser` | `124` (GDI timeout cap) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | `0` | `afacc6e5f831f0f8` | `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `wall=500.94ms` |
| `d3d12_imgui_workstation` | `0` | `df4839aa9cb1db58` | `hle_calls=26459`, `hle_errors=0`, `live_com_leaked=0`, `wall=686.12ms` |
| `d3d12_mesh_shader_scene` | `0` | `4ec3ecd37ed86011` | `hle_calls=104`, `hle_errors=0`, `live_com_leaked=0`, `wall=394.01ms` |
| `d3d12_dxr_pipeline_scene` | `0` | `3556f49e175bcc01` | `hle_calls=140`, `hle_errors=0`, `live_com_leaked=0`, `wall=575.23ms` |
| `zig_mt_workstation` | `0` | `536c74b9c875ddc0` | `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `wall=653.00ms` (visually inspected: 4 spheres, clean HUD) |
| `audio_decoders_probe` | `0` | n/a | `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `wall=442.36ms` |

## 5. Verification

- WSL: `cargo fmt --all -- --check`, `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`, `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`, and `cargo test -p al-runtime --lib linux64_detect_bin_layout_root_distinguishes_toolchain_roots`.
- Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`): `xtask policy` and `xtask devlog-check`.
