# Entry #587 - M12 Upstream `ocornut/imgui` Win32 DX11 & OpenGL3 Demos + Official Prebuilt Go (`fzf`/`esbuild`) and MSVC (`fd`/`bat`) Win64 Binaries

**Date:** 2026-12-22
**Branch:** `entry587-m12-imgui-dx11-gl3-and-prebuilt-go-msvc-binaries` (from `748bb64`)
**Scope:** M12 app compatibility verification only (0 Rust source files modified; 0 external crates added).

## 1. Unmodified Upstream `ocornut/imgui` Win32 DX11 & OpenGL3 Demos (`MIT`)

Reusing the upstream `ocornut/imgui` (`1.93.2 WIP (19313)`) checkout and core object files from Wave 77 (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w77/deps/imgui`), we compiled two additional unmodified Win32 example binaries with `zig c++ 0.15.2` (`x86_64-windows-gnu`) under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w78/bin/`:

- **Win32 + Direct3D 11 (`examples/example_win32_directx11/main.cpp` + `backends/imgui_impl_dx11.cpp` + `backends/imgui_impl_win32.cpp`):**
  - Linked against `-ld3d11 -ldxgi -ld3dcompiler_47 -ldwmapi -lgdi32 -luser32 -lkernel32 -lole32 -lshell32 -luuid`.
  - Result: `exit_code=0 (crt_exit)`, `relocs=2188`, `seh_entries=2643`, `imports=151 (hle=17, host=132, unresolved=0)`, `hle_calls=1355`, `hle_errors=0`, `pso_compiled=1`, `live_com_leaked=0`, `wall=850.77ms`.
  - Swapchain: `LinuxWayland 1280x800`, `VK_FORMAT_44`, `Mailbox`, `presented=15`, `recreates=1`, `blits=15`, `quad_fallbacks=0`.
  - Visual check (`imgui_dx11.png`, `1280x800`, `non_black_px=1024000`, `sha256=7d23b0989a744756...`): Crisp rendering of both the `Hello, world!` control panel (checkboxes, float slider, RGB clear color `(115, 140, 153)`, button, `43.8 FPS` readout on `llvmpipe`) and the `Dear ImGui Demo` window with menu bar and all 8 collapsing headers.
- **Win32 + OpenGL 3 (`examples/example_win32_opengl3/main.cpp` + `backends/imgui_impl_opengl3.cpp` + `backends/imgui_impl_win32.cpp`):**
  - Linked against `-lopengl32 -ldwmapi -lgdi32 -luser32 -lkernel32 -lole32 -lshell32 -luuid`.
  - Result: `exit_code=0 (crt_exit)`, `relocs=2250`, `seh_entries=2652`, `imports=163 (hle=16, host=138, unresolved=0)`, `hle_calls=1262`, `hle_errors=0`, `live_com_leaked=0`, `wall=1236.85ms`.
  - Visual check (`imgui_gl3.png`, `1280x800`, `non_black_px=1024000`, `sha256=cb3d0ff42205dbd4...`): Clean, nearly pixel-identical rendering to the DX11 capture (`Hello, world!` + `Dear ImGui Demo`, `24.8 FPS` on `llvmpipe` software GL).

Together with Entry #586 (`example_win32_directx12`), this completes the unmodified upstream `ocornut/imgui` Win32 trifecta across DX12, DX11, and OpenGL 3.

## 2. Official Prebuilt Win64 Release Binaries (Zero Recompilation)

Downloaded directly from official GitHub Releases and the `@esbuild/win32-x64` npm package into `/mnt/d/AnotherLayer-cache/wsl-test-apps/w78/prebuilt/` and run unmodified under `al-run --exec`:

| App | Toolchain / Runtime | Size | Workload | Exit | Relocs / SEH | Imports (`unresolved`) | `hle_calls` (`errors`) | `dyn_load` / `dyn_proc` | Wall | Exact Output / Verification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sharkdp/fd` `v10.5.2` (`MIT/Apache-2.0`) | MSVC Rust (`x86_64-pc-windows-msvc`) | 4.0 MB | `--version` | `0 (ExitProcess)` | `10044` / `8017` | `142` (`0`) | `1540` (`0`) | `2` / `3` | `196.65ms` | `fd 10.5.2` |
| `sharkdp/fd` `v10.5.2` | MSVC Rust (`x86_64-pc-windows-msvc`) | 4.0 MB | `-e txt .` | `0 (ExitProcess)` | `10044` / `8017` | `142` (`0`) | `7534` (`0`) | `2` / `3` | `223.56ms` | `alpha.txt`, `fzf_input.txt`, `sub\beta.txt` |
| `sharkdp/bat` `v0.27.0` (`MIT/Apache-2.0`) | MSVC Rust (`x86_64-pc-windows-msvc`) | 8.1 MB | `--version` | `0 (ExitProcess)` | `14576` / `13451` | `166` (`0`) | `1141` (`0`) | `2` / `3` | `241.88ms` | `bat 0.27.0 (a1a7917)` |
| `sharkdp/bat` `v0.27.0` | MSVC Rust (`x86_64-pc-windows-msvc`) | 8.1 MB | `--paging=never --color=always sample.rs` | `0 (ExitProcess)` | `14576` / `13451` | `166` (`0`) | `84327` (`0`) | `2` / `3` | `328.13ms` | Exact `sample.rs` output with ANSI escape codes (`1701` bytes) |
| `junegunn/fzf` `v0.76.0` (`MIT`) | Go (`windows_amd64`) | 6.1 MB | `--version` | `0 (ExitProcess)` | `25666` / `4642` | `48` (`0`) | `303` (`0`) | `10` / `18` | `206.12ms` | `0.76.0 (96b2a980)` |
| `junegunn/fzf` `v0.76.0` | Go (`windows_amd64`) | 6.1 MB | `--filter=layer` (stdin) | `0 (ExitProcess)` | `25666` / `4642` | `48` (`0`) | `388` (`0`) | `10` / `20` | `201.25ms` | `layer_cake`, `AnotherLayer` |
| `evanw/esbuild` `0.28.2` (`MIT`) | Go (`windows_amd64`) | 12 MB | `--version` | `0 (ExitProcess)` | `50660` / `7949` | `50` (`0`) | `349` (`0`) | `6` / `14` | `250.51ms` | `0.28.2` |
| `evanw/esbuild` `0.28.2` | Go (`windows_amd64`) | 12 MB | `entry.ts --bundle --minify` | `0 (ExitProcess)` | `50660` / `7949` | `50` (`0`) | `819` (`0`) | `8` / `25` | `270.27ms` | `(()=>{function r(o,t){return o+t}var n="AnotherLayer";var e=r(40,2);console.log(\`${n}: ${e}\`);})();` |

All four prebuilt binaries (including both Go `windows_amd64` runtime executables exercising `kernel32`, `ntdll`, `bcryptprimitives`, `powrprof`, and `ws2_32` dynamic loading) ran cleanly on the first attempt with zero unresolved imports, zero HLE errors, zero W^X violations, and zero leaked COM objects. No fixes to `crates/al-hle/` or `crates/al-runtime/` were needed.

## 3. Standard Regression Sweep (10 Apps)

| App | Exit | Capture `sha256` | Key Telemetry |
| --- | --- | --- | --- |
| `7zFM` | `124` (GDI timeout cap) | `a33a16ffb6d066dc` | Valid PNG captured (unchanged) |
| `Notepad3` | `124` (GDI timeout cap) | `1039bcb503800e46` | Valid PNG captured (unchanged) |
| `CactusViewer` | `0` | `1dd7182b09092002` | `hle_calls=6315`, `hle_errors=0`, `live_com_leaked=17`, `wall=582.53ms` |
| `sqlite3_win32_browser` | `124` (GDI timeout cap) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | `0` | `afacc6e5f831f0f8` | `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `wall=542.38ms` |
| `d3d12_imgui_workstation` | `0` | `df4839aa9cb1db58` | `hle_calls=26459`, `hle_errors=0`, `live_com_leaked=0`, `wall=716.76ms` |
| `d3d12_mesh_shader_scene` | `0` | `4ec3ecd37ed86011` | `hle_calls=110`, `hle_errors=0`, `live_com_leaked=0`, `wall=358.86ms` |
| `d3d12_dxr_pipeline_scene` | `0` | `3556f49e175bcc01` | `hle_calls=135`, `hle_errors=0`, `live_com_leaked=0`, `wall=573.50ms` |
| `zig_mt_workstation` | `0` | `30c25117ac580f92` | `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `wall=688.83ms` |
| `audio_decoders_probe` | `0` | n/a | `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `wall=406.46ms` |

## 4. Verification

- Windows `xtask policy` and `xtask devlog-check` run cleanly against `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`.
- No Rust crates or `Cargo.toml`/`Cargo.lock` were modified, so WSL `cargo clippy` / `cargo test` were not needed.
