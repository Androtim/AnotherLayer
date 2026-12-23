# Entry #689: M12 Prebuilt `CactusViewer`, `Tracy Profiler`, and `libwebp` on Linux

**Date:** 2026-12-23
**Branch:** `entry689-m12-prebuilt-cactusviewer-tracy-libwebp-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed three unmodified official prebuilt Windows x64 open-source C/C++ suites (zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL: `Wassimulator/CactusViewer` `v2.3.0` (`BSD-2-Clause`), `wolfpld/tracy` `v0.15.1` (`BSD-3-Clause`), and `Google libwebp` `1.6.0` (`BSD-3-Clause`). Static `--inspect-only` audits resolved `100%` of imports across all eight target executables on Linux HLE (`linux_unresolved_imports=0`), so no edits to `crates/al-hle/src/win64_os_ext/` were required.

- **`Wassimulator/CactusViewer` `v2.3.0` (`BSD-2-Clause`, C++ Win32 + D3D11 + WIC + GDI+, `2,997,248` B):** Resolved `201/201` static imports on Linux HLE (`unresolved=0`). Note that the upstream repository lives under `Wassimulator/CactusViewer` (the requested `Wunkolo/CactusViewer` URL returned HTTP 404). In headless `--exec` probes (`timeout 8s`), `CactusViewer.exe` created its main Win32 window (`CactusViewer`, `700x800`, `hwnd=0x10001`), positioned it at `(610, 140)`, and called `ShowWindow(SW_SHOW=5)` (`visible=true`). When invoked with `pattern_256.png`, it decoded the image and resized its window to `700x700` at `(610, 190)` before entering its idle message loop.
- **`wolfpld/tracy` `v0.15.1` (`BSD-3-Clause`, C++ MSVC + GLFW + OpenGL 3.2 + Dear ImGui):** Resolved `100%` of Linux HLE imports across all four audited binaries (`tracy-profiler.exe`: `504/504`, `tracy-capture.exe`: `150/150`, `tracy-csvexport.exe`: `144/144`, `tracy-update.exe`: `228/228`), including all `17` `WLDAP32.dll` ordinal imports already mapped in `human_cpp_batch2.rs` to `cli_batch9_ext.rs`. `tracy-capture.exe --help`, `tracy-csvexport.exe --help`, and `tracy-update.exe --help` printed version `0.15.1 / 460c346` and full usage output with `hle_errors=0`, `import_calls_stubbed=0`, `import_calls_unhandled=0`, and `rows_lost=0`. In live startup probes (`timeout 8s`), `tracy-profiler.exe` created its `GLFW message window` (`1x1`) and main `Tracy Profiler 0.15.1` window (`1650x960`), initialized OpenGL `3.2` through `wgl_linux_bridge` (`llvmpipe`, Mesa `26.0.8`), resolved `69` GL procedures (`unresolved=[]`), and presented `SwapBuffers #1-#5` on Wayland (`#1` on `AL_HEADLESS=1` surfaceless EGL).
- **`Google libwebp` `1.6.0` (`BSD-3-Clause`, C SIMD CLI tools):** `cwebp.exe`, `dwebp.exe`, and `webpinfo.exe` resolved `98/98`, `100/100`, and `89/89` imports on Linux HLE (`unresolved=0`). All three passed `-version` (`exit_code=0`, `hle_errors=0`). Running inside the VFS sandbox working directory (`out/libwebp/`), the lossless round-trip (`cwebp -lossless -z 6` -> `dwebp`) produced a `1,540` B WebP and decoded back to 100% pixel-identical RGB bytes (`pixel_exact=True`), and the lossy round-trip (`cwebp -q 90` -> `dwebp`) produced a `2,516` B WebP with `40.75 dB` RGB PSNR (`cwebp` reported `49.38 dB` Y-U-V-All PSNR). `webpinfo.exe` validated both `VP8L` (lossless) and `VP8` (lossy) RIFF containers with `No error detected.`

## Official Binaries

All downloads, fixtures, inspection JSONs, traces, logs, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w106_689/`.

- `CactusViewer.exe` (`v2.3.0`, `2,997,248` B): `f9e4bea5427af9bf244ed57e67f1edc4fa20408bb64cc0f8b43ac030ae9cd234`
  - `https://github.com/Wassimulator/CactusViewer/releases/download/v2.3.0/CactusViewer.exe`
- `windows-0.15.1.zip` (`30,786,096` B): `1fd17683dc6b3abe9fab5c61fb9a65d1b752ba642eab4c47fa4096bac9ef6443`
  - `https://github.com/wolfpld/tracy/releases/download/v0.15.1/windows-0.15.1.zip`
- `libwebp-1.6.0-windows-x64.zip` (`4,106,264` B): `48886f506b21f62e4661f0f4cbfca19800897c385128e8902542d29a950c93f1`
  - `https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0-windows-x64.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `CactusViewer.exe` | `v2.3.0` | BSD-2-Clause | `2,997,248` B | `f9e4bea5427af9bf244ed57e67f1edc4fa20408bb64cc0f8b43ac030ae9cd234` | 10 sections, 40 reloc blocks / 2,510 entries, 545 B TLS, 6,413 SEH, 399,621 insns, 201 imports (`hle=21 host=177 stub=3 unres=0`, Linux `201/201`) |
| `tracy-profiler.exe` | `v0.15.1` | BSD-3-Clause | `49,399,808` B | `6d385df12b11c2e6ee28033aa2b9a1eae6b631d3afffc7a12f86988cde47962f` | 6 sections, 2,988 reloc blocks / 266,290 entries, 404 B TLS (2 callbacks), 14,665 SEH, 1,386,325 insns, 504 imports (`hle=32 host=444 stub=11 unres=17`, Linux `504/504`) |
| `tracy-capture.exe` | `v0.15.1` | BSD-3-Clause | `13,992,960` B | `55e149623f497911cc5f9d3f6c7ec4d03fbd4be87cd2d9a600aa7f3bf3866d6c` | 6 sections, 112 reloc blocks / 23,580 entries, 8 B TLS, 2,825 SEH, 342,969 insns, 150 imports (`hle=21 host=129 stub=0 unres=0`, Linux `150/150`) |
| `tracy-csvexport.exe` | `v0.15.1` | BSD-3-Clause | `13,888,512` B | `1c24b96bfab585c9aedb7311075a6922e3cb06f7604f5a379cfa8537eadbb6b8` | 6 sections, 112 reloc blocks / 23,462 entries, 372 B TLS (2 callbacks), 2,892 SEH, 319,095 insns, 144 imports (`hle=13 host=131 stub=0 unres=0`, Linux `144/144`) |
| `tracy-update.exe` | `v0.15.1` | BSD-3-Clause | `14,035,968` B | `33ab91c62fdacc40fc6cc2dedf3bda8ed012ae905da1d67878a5ff9188feb4b9` | 6 sections, 114 reloc blocks / 23,618 entries, 8 B TLS, 3,132 SEH, 349,826 insns, 228 imports (`hle=13 host=211 stub=4 unres=0`, Linux `228/228`) |
| `cwebp.exe` | `1.6.0` | BSD-3-Clause | `753,664` B | `6a2f5cb5dce71366353ab1d9caf9c636e039f25703acfce1c148eed346f2f72a` | 7 sections, 14 reloc blocks / 880 entries, 0 B TLS, 2,182 SEH, 137,291 insns, 98 imports (`hle=16 host=81 stub=1 unres=0`, Linux `98/98`) |
| `dwebp.exe` | `1.6.0` | BSD-3-Clause | `512,512` B | `17c1488bf84b7834e9aa908bb40afd0be2e55d57567d210e96336c56bb6ae993` | 7 sections, 12 reloc blocks / 864 entries, 0 B TLS, 1,452 SEH, 87,547 insns, 100 imports (`hle=16 host=83 stub=1 unres=0`, Linux `100/100`) |
| `webpinfo.exe` | `1.6.0` | BSD-3-Clause | `324,096` B | `4d157aed90e730305500ef5ba67a2484d7001fb901af42137f581a4fb0164ed3` | 7 sections, 12 reloc blocks / 870 entries, 0 B TLS, 891 SEH, 48,403 insns, 89 imports (`hle=16 host=72 stub=1 unres=0`, Linux `89/89`) |

## HLE Audit & Runtime Notes

No changes were made to `crates/al-hle/src/win64_os_ext/`. Every inspected executable reported `linux_unresolved_imports=0`, and every completed CLI trace reported `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, `va_fault_count=0`, `ud_traps_unhandled=0`, `rows_lost=0`, and `wx_violations=0`.

- **`tracy-profiler.exe` `WLDAP32.dll` ordinals:** Single-PE host-forwarded `--inspect-only` reports `17` unresolved `WLDAP32.dll` ordinals (`#22, #26, #27, #30, #32, #33, #35, #41, #46, #50, #60, #79, #143, #200, #211, #217, #301`), which are already mapped in `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs` to the sandboxed LDAP stubs in `cli_batch9_ext.rs` (Linux HLE coverage `504/504`).
- **`CactusViewer.exe` `SHELL32.dll!#25` (`ILCombine`), `d3d11.dll`, `D3DCOMPILER_47.dll`, and `gdiplus.dll`:** Already wired in `gui_apps_batch10.rs`, `gui_apps_batch2.rs`, and `d3dcompiler_ext.rs` (Linux HLE coverage `201/201`).
- **VFS sandbox path behavior with `cwebp.exe`:** Passing an absolute host path outside the process working directory (`/mnt/d/.../fixtures/pattern_256.png` while cwd was outside `/mnt/d/...`) or a parent-escaping relative path (`../out/libwebp/...`) was properly rejected by `VfsRouter::resolve_guest_path` with `HRESULT_ERROR_ACCESS_DENIED` (`0x80070005`) inside `SHCreateStreamOnFileW`. Running with `cwd=/mnt/d/AnotherLayer-cache/wsl-test-apps/w106_689/out/libwebp/` kept all input/output paths inside the sandbox root and executed `SHCreateStreamOnFileW` plus `windowscodecs.dll!CoCreateInstance(CLSID_WICImagingFactory)` with zero errors.
- **Event-loop GUI trace note (out-of-scope):** When `timeout` sends `SIGTERM` to an idle GUI event loop (`CactusViewer.exe` or `tracy-profiler.exe`), `al-run` exits without flushing `--trace-out` JSON.

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry689-m12-prebuilt-cactusviewer-tracy-libwebp-and-hle-exports` (based on `eb9d98a`).

### `Wassimulator/CactusViewer` `v2.3.0` (C++ Win32 + D3D11 + WIC, BSD-2-Clause)

| Workload | Result | Details |
| :--- | :--- | :--- |
| `CactusViewer.exe --help` (`timeout 8s`) | Window opened, stayed in event loop | Created `CactusViewer` window (`700x800` at `(610, 140)`); timed out after `8.0s` as expected for a GUI viewer with no `--help` exit path |
| `CactusViewer.exe` (no args, `timeout 8s`) | Window opened, `ShowWindow(5)` | `hwnd=0x10001 cls="CactusViewer" (700x800) style=0x00cf0000 nc_ret=1 c_ret=0`; `ShowWindow cmd=5 prev=false now=Some(true)` |
| `CactusViewer.exe` (`AL_HEADLESS=1 AL_GDI_TRACE=1 AL_DWRITE_TRACE=1`, `timeout 8s`) | Window opened, `ShowWindow(5)` | Same clean window lifecycle under headless EGL (`libEGL` `/dev/dri/renderD128` permission warning only) |
| `CactusViewer.exe pattern_256.png` (`--max-frames 3`, `timeout 8s`) | Opened, decoded image, resized window | After initial `700x800` show, repositioned and resized to `700x700` at `(610, 190)` (`flags=0x14`) matching the square `256x256` input PNG |

### `wolfpld/tracy` `v0.15.1` (C++ MSVC + GLFW + OpenGL 3.2 + Dear ImGui, BSD-3-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tracy-capture.exe --help` | `1` (`crt_exit`) | `11` / `0` | `0` | `312.77 ms` | Printed `tracy-capture 0.15.1 / 460c346` and full usage (upstream returns exit code `1` on usage) |
| `tracy-csvexport.exe --help` | `0` (`crt_exit`) | `27` / `0` | `0` | `229.57 ms` | Printed `tracy-csvexport 0.15.1 / 460c346` and full option list |
| `tracy-update.exe --help` | `1` (`crt_exit`) | `27` / `0` | `0` | `184.07 ms` | Printed `tracy-update 0.15.1 / 460c346` and full usage (upstream returns exit code `1` on usage) |
| `tracy-profiler.exe` (Wayland, `timeout 4s-8s`) | Timeout (event loop) | OpenGL active | `0` | `4-8 s` | Created `GLFW message window` (`1x1`) and `Tracy Profiler 0.15.1` (`1650x960`), WGL/EGL `1.5` on `llvmpipe` Mesa `26.0.8` (GL `4.5 Compat`), promoted `3.2` context, `69` GL procs resolved (`unresolved=[]`), `SwapBuffers #1-#5` |
| `tracy-profiler.exe` (`AL_HEADLESS=1`, `timeout 10s`) | Timeout (event loop) | OpenGL active | `0` | `10 s` | Surfaceless EGL `1.5`, promoted `hglrc=0x57474c02` to `1650x960`, `SwapBuffers #1` captured (`non_zero=false non_uniform=false`) |

Note on `tracy-profiler.exe` captured PNG: with `AL_WGL_TRACE=1 --max-frames 5 --capture tracy_frame.png` on Wayland, frame `#1` captured `non_zero=false non_uniform=false`, frame `#2` captured `non_zero=true non_uniform=false` (uniform dark background clear before first widget draw), and the loop stopped after `SwapBuffers #4` (20s window) / `#5` (4s window) while waiting in the event loop.

### `Google libwebp` `1.6.0` (C SIMD, BSD-3-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cwebp.exe -version` | `0` (`ExitProcess`) | `68` / `0` | `0` | `218.08 ms` | `1.6.0`, `libsharpyuv: 0.4.2` |
| `dwebp.exe -version` | `0` (`ExitProcess`) | `68` / `0` | `0` | `178.22 ms` | `1.6.0` |
| `webpinfo.exe -version` | `0` (`ExitProcess`) | `68` / `0` | `0` | `163.40 ms` | `WebP Decoder version: 1.6.0` |
| `cwebp.exe -lossless -z 6 pattern_256.png -o pattern_lossless.webp` | `0` (`ExitProcess`) | `394` / `0` | `0` | `206.14 ms` | Wrote `1,540` B WebP (`0.19 bpp`, `PREDICTION CROSS-COLOR-TRANSFORM`) via `SHCreateStreamOnFileW` + WIC |
| `dwebp.exe pattern_lossless.webp -o pattern_lossless_decoded.png` | `0` (`ExitProcess`) | `136` / `0` | `0` | `125.25 ms` | Decoded `256x256` lossless PNG; 100% pixel-exact RGB match |
| `webpinfo.exe pattern_lossless.webp` | `0` (`ExitProcess`) | `80` / `0` | `0` | `107.75 ms` | `Chunk VP8L at offset 12, length 1528`, `Format: Lossless (2)`, `No error detected.` |
| `cwebp.exe -q 90 pattern_256.png -o pattern_q90.webp` | `0` (`ExitProcess`) | `121` / `0` | `0` | `164.73 ms` | Wrote `2,516` B WebP (`0.31 bpp`, `Y-U-V-All-PSNR 50.32 48.32 47.62 49.38 dB`) |
| `dwebp.exe pattern_q90.webp -o pattern_q90_decoded.png` | `0` (`ExitProcess`) | `90` / `0` | `0` | `149.05 ms` | Decoded `256x256` lossy PNG; RGB PSNR `40.75 dB` (`> 40 dB`) |
| `webpinfo.exe pattern_q90.webp` | `0` (`ExitProcess`) | `80` / `0` | `0` | `1,144.60 ms` | `Chunk VP8 at offset 12, length 2504`, `Width: 256`, `Height: 256`, `Format: Lossy (1)`, `No error detected.` |

Note: An earlier `webpinfo.exe pattern_q90.webp` invocation ran concurrently with a background probe completion and received `SIGINT` (`rc=-2`); the clean sequential retry succeeded with `exit_code=0` and `hle_errors=0`.

## Pixel Verification & Output SHA-256 Hashes

- `out/libwebp/pattern_256.png` (`256x256` RGB, `171,791` B): `f47ddd0272a76632a734bf90136c3fb066e40e2ea7fae7f7b9ceeecf7967288d`
- `out/libwebp/pattern_lossless.webp` (`1,540` B): `4cc8cd991292c701e9db38f1e3fea0154e7d1427b30873c6da974c327d783aa9`
- `out/libwebp/pattern_lossless_decoded.png` (`196,947` B): `13a1d67c5cde666499dfbe53faad28b518fa9e3dd9bad8ef9deb03469c975740` (`pixel_exact=True` against Python RGB buffer)
- `out/libwebp/pattern_q90.webp` (`2,516` B): `41e6f896ae51679803a539a9bcc971890724129691e90883b4e063b83ec49d01`
- `out/libwebp/pattern_q90_decoded.png` (`196,947` B): `0296da684fb6f4ecb18c6ebfcb868fd884d45a8b1a509be9965db3d5d5f32093` (`mse=5.4717`, `psnr=40.75 dB`, `max_abs_err=31`)

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `0.04s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`fmt_rc=0`).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`clippy_rc=0`, `0` warnings, `1m 43s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0 ignored; 0.27s`).
  - `cargo test -p al-hle --lib -q`: passed (`1130 passed; 0 failed; 1 ignored; 11.37s`).
  - `cargo run -p xtask -- policy`: `PASS (1310 files scanned under /mnt/d/AnotherLayer-wt-689)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-689)`.
