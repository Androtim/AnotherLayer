# Entry #588 - M12 Official Prebuilt Win64 Desktop GUI Apps: `lite-xl`, `LÖVE 2D`, and `Tracy Profiler`

**Date:** 2026-12-22
**Branch:** `entry588-m12-prebuilt-gui-litexl-love2d-tracy` (from `00f679c`)
**Scope:** Real unmodified official Win64 portable GUI releases (zero recompilation) plus a general VFS path-resolution bug fix in `crates/al-hle/`. Zero external crates added (`Cargo.toml` and `Cargo.lock` untouched).

## 1. Official Prebuilt Win64 GUI Release Results (Wave 79)

All official portable archives were downloaded directly from GitHub Releases into `/mnt/d/AnotherLayer-cache/wsl-test-apps/w79/prebuilt/` and executed unmodified under `al-run --exec`:

| App | Release Archive | Stack / Structure | Exit | Relocs / SEH / TLS | Imports (`unresolved`) | `hle_calls` (`errors`) | `dyn_load` / `dyn_proc` | Wall | Capture (`sha256`) | Visual Verification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lite-xl/lite-xl` (`MIT`) | `lite-xl-v2.1.8-windows-x86_64.zip` (4.5 MB exe) | SDL2 + Lua 5.4 + FreeType + PCRE2 | `124` (GDI timeout cap, 79+ live `wl_shm` frames) | `7628` / `5579` / 8 B + 2 cbs | `442` (`0` on Linux HLE) | live GDI loop | n/a (timeout) | 25s cap | `lite_xl_fixed.png` (`1536x864`, `6460c0614c4103ec`) | Sidebar shows `D:\` (`data`, `doc`, `sample.c`); tab `sample.c` (clean, no `*`); all 23 lines of C syntax-highlighted cleanly; status bar `sample.c 1:1 4% spaces: 4 \| 23 lines \| LF` |
| `love2d/love` (`Zlib`) | `love-11.5-win64.zip` (multi-DLL: `love.exe`, `love.dll`, `SDL2.dll`, `lua51.dll`, `OpenAL32.dll`, `mpg123.dll`, `msvcp120.dll`, `msvcr120.dll`) | Multi-DLL OpenGL + LuaJIT + SDL2 + OpenAL | `0 (ExitProcess)` | `56` / `40` / none | `83` (`71` from co-located DLLs) | `129342` (`0`) | `16` / `872` | `2464.25ms` | `love_fixed.png` (`960x540`, `0bd24e53031a7460`) | Crisp `AnotherLayer LOVE 11.5 Win64 - frame 15` text, 16 gradient bars, yellow circle moved right from frame 1 (`x=272`) to frame 15 (`x=440`); `opengl32.dll=3402`, `live_com_leaked=0`, `wx_violations=0` |
| `wolfpld/tracy` (`BSD-3-Clause`) | `windows-0.15.1.zip` (49.4 MB `tracy-profiler.exe`) | GLFW + OpenGL + ImGui + FreeType + zstd | `0 (crt_exit)` | `266290` / `14665` / 404 B + 2 cbs | `504` (`17` `WLDAP32` ordinals mapped at runtime) | `17757` (`0`) | `8` / `22` | `1018.91ms` | `tracy_fixed.png` (`1650x960`, `db9a1c0ea388a15f`) | Crisp `Get started` panel (`Tracy Profiler 0.15.1`, `Manual`, `Web`, `Chat`, `Sponsor`, `127.0.0.1`, `Connect`, `Open saved trace`) and `Achievements` dialog with bold/italic/regular FreeType text and icons; `live_com_leaked=0`, `wx_violations=0` |

Notes on individual apps:

- **`love.exe` 11.5:** Runs the entire unmodified multi-DLL stack including LuaJIT (`lua51.dll`) with zero memory-reservation blockers. One benign stderr line from OpenAL Soft's WASAPI mixer thread appears during shutdown (`AL lib: (EE) ALCwasapiPlayback_mixerProc: WaitForSingleObjectEx error: 0x102`, i.e., `WAIT_TIMEOUT`), with zero HLE errors and clean `exit_code=0`.
- **`tracy-profiler.exe` v0.15.1:** Swap #1 is empty and swaps #2 and #3 are the solid dark ImGui init clear frame; the full UI renders cleanly at swap #4 (`AL_WGL_CAPTURE_PATH` + `AL_WGL_CAPTURE_SWAP=4`, `--max-frames 6`). The `--inspect-only` audit currently flags `VCRUNTIME140.dll!__intrinsic_setjmp`, `__std_terminate`, and `longjmp` as unresolved in its static Linux report, though the runtime symbol table already routes them and `tracy-profiler.exe` runs with zero errors.

## 2. Root-Cause Bug Fix: `VfsRouter::resolve_guest_path` Tuple Misuse

On the initial run of `lite-xl.exe` with `sample.c`, the editor UI rendered cleanly, but the sidebar showed the Linux mount root (`/mnt/d/AnotherLayer-cach`) and `sample.c*` opened as an empty unsaved buffer.

Root cause: `VfsRouter::resolve_guest_path()` returns `Ok((mount_host_root, resolved_host_path))`, not `Ok((guest_path, host_path))`. Three call sites in `crates/al-hle/` read `.0` (`mount_host_root`) as if it were the resolved guest or host file path:

1. **`crates/al-hle/src/vfs.rs`:** Added `VfsRouter::guest_cwd(&self) -> Option<String>` next to `set_guest_cwd`.
2. **`crates/al-hle/src/win64_os_ext/gui_apps_ext.rs` (`hle_wfullpath`):** Previously returned `mount_host_root` from `resolve_guest_path(&rel).0`, which caused `lite-xl`'s `_wfullpath(NULL, L"sample.c", 0)` to return the Linux host directory root so subsequent `_wstat` failed and opened a new empty file. Now normalizes the guest path against `vfs.guest_cwd()` using the shared `ucrt_cli_ext::normalize_win_or_posix_fullpath` helper and sets `errno = 0` on success.
3. **`crates/al-hle/src/win64_os_ext/cli_batch10_ext.rs` (`normalize_dos_to_nt_path`):** Replaced the same `.0` misuse with `vfs.guest_cwd()` + `normalize_win_or_posix_fullpath`.
4. **`crates/al-hle/src/win64_os_ext/cli_batch_ext.rs` (`resolve_sandbox_file_access`):** Changed `.map(|(p, _)| p)` to `.map(|(_, p)| p)` so file permission inspection reads metadata for the resolved file rather than the mount root directory.

Added headless-CI-safe unit test `win64_os_ext::gui_apps_ext::tests::wfullpath_with_attached_vfs_returns_guest_path_not_host_root` (guarded by `DetachGuard::lock()`), verifying that `_wfullpath` returns `D:\sample.c` (never leaking the host mount root) and that `_wstat` succeeds on the returned path.

## 3. Standard Regression Sweep (10 Apps)

| App | Exit | Capture `sha256` | Key Telemetry |
| --- | --- | --- | --- |
| `7zFM` | `124` (GDI timeout cap) | `a33a16ffb6d066dc` | Valid PNG captured (unchanged) |
| `Notepad3` | `124` (GDI timeout cap) | `1039bcb503800e46` | Valid PNG captured (unchanged) |
| `CactusViewer` | `0` | `1dd7182b09092002` | `hle_calls=6312`, `hle_errors=0`, `live_com_leaked=17`, `wall=670.27ms` |
| `sqlite3_win32_browser` | `124` (GDI timeout cap) | `b1f17f4868905aec` | `SQLITE3_UI_DONE fails=0 total_rows=36 wal=1 fts_hits=2` |
| `comctl32_inspector` | `0` | `afacc6e5f831f0f8` | `hle_calls=240`, `hle_errors=0`, `live_com_leaked=0`, `wall=466.03ms` |
| `d3d12_imgui_workstation` | `0` | `df4839aa9cb1db58` | `hle_calls=26459`, `hle_errors=0`, `live_com_leaked=0`, `wall=670.71ms` |
| `d3d12_mesh_shader_scene` | `0` | `4ec3ecd37ed86011` | `hle_calls=104`, `hle_errors=0`, `live_com_leaked=0`, `wall=363.59ms` |
| `d3d12_dxr_pipeline_scene` | `0` | `3556f49e175bcc01` | `hle_calls=132`, `hle_errors=0`, `live_com_leaked=0`, `wall=568.48ms` |
| `zig_mt_workstation` | `0` | `fd8632e0716656ce` | `hle_calls=863`, `hle_errors=0`, `live_com_leaked=0`, `wall=621.71ms` (inspected: 4 spheres, `frames=11`, `tiles=44`, `wait_all_ok=11`, `VirtualProtect=OK`, `TLS=0x5a00`) |
| `audio_decoders_probe` | `0` | n/a | `xa2=0 wasapi=0 dsound=0 wav_eq_flac=1`, `hle_errors=0`, `wall=406.65ms` |

## 4. Verification

- WSL: `cargo fmt --all -- --check`, `cargo clippy -p al-hle --tests -j 2 -- -D warnings`, `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`, and `cargo test -p al-hle --lib -q`.
- Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`): `xtask policy` and `xtask devlog-check`.
