# Entry #767: M12 protoc, flatc, libwebp, and slangc Batch 13

**Date:** 2026-12-23
**Branch:** `entry767-m12-protoc-flatc-libwebp-slang-batch13`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and tested four official, unmodified Windows x64 open-source C/C++ releases (strictly permissive licenses: BSD-3-Clause, Apache-2.0, and MIT; stored strictly in `/tmp/al_test_767/` outside the repo) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Added `13` missing Win64 exports in `crates/al-hle/src/win64_os_ext/human_cpp_batch13.rs` across `4` DLL groups (`msvcrt.dll`, `kernel32.dll`/`kernelbase.dll`, `user32.dll`, and `opengl32.dll`), and fixed a real Win32 extended-length path (`\\?\` / `//?/`) handling bug in `crates/al-hle/src/win64_os_ext/cli_batch2_ext.rs` uncovered when `protoc.exe` compiled `.proto` schemas to C++ files.

### Live-Verified End-to-End (exit_code=0, hle_errors=0, wx_violations=0, live_com_leaked=0)

1. **`protocolbuffers/protobuf` `v37.1` (BSD-3-Clause, C++ MinGW-w64: `protoc.exe`):**
   - Import coverage: `210/211` before batch 13 (missing `msvcrt.dll!_putenv`), `211/211` after (`hle=18`, `host=191`, `stub=2`, `unresolved=0`).
   - `--version`: printed `libprotoc 37.1` (`hle_calls=3,245`, `hle_errors=0`, `wall=278.38ms`).
   - First full C++ generation run (`-I. --cpp_out=out --descriptor_set_out=out/entity.desc --include_source_info entity.proto`) failed with `.: warning: directory does not exist.` and `out/: Permission denied`. Disassembling `protoc.exe`'s `as_windows_path` wrapper confirmed it prepends `\\?\` before calling `_waccess`, and `cli_batch2_ext::CliBatch2State::resolve_host_path` was rejecting `\\?\` with `EACCES` (`13`) before delegating to the runtime path hook.
   - After unwrapping `\\?\` / `//?/` in `cli_batch2_ext.rs` (while still rejecting `\\?\UNC\...`, plain UNC/device paths, `\??\`, and `..` traversal):
     - `-I. --cpp_out=out --descriptor_set_out=out/entity.desc --include_source_info entity.proto` exited `0` (`hle_calls=58,397`, `hle_errors=0`, `wall=2685.41ms`), emitting `entity.pb.h` (`36,312` B, verified `class EntityState`, `class Vec3`, `TEAM_ALPHA`), `entity.pb.cc` (`38,507` B), and `entity.desc` (`1,010` B, verified `entity.proto`, `EntityState`).
     - `--cpp_out=. entity.proto` also exited `0` (`hle_calls=57,773`, `hle_errors=0`, `wall=3838.66ms`), emitting `entity.pb.h` and `entity.pb.cc` in place.
     - `--cpp_out=entity.zip entity.proto` exited `0` (`75,039` B archive containing `entity.pb.h` and `entity.pb.cc`).

2. **`google/flatbuffers` `v26.12.11` (Apache-2.0, C++ MSVC: `flatc.exe`):**
   - Import coverage: `100/100` (`hle=14`, `host=85`, `stub=1`, `unresolved=0`).
   - `--version`: printed `flatc version 26.12.11` (`hle_calls=1,086`, `wall=244.30ms`).
   - `--cpp -o out scene.fbs`: generated `scene_generated.h` (`9,992` B, `hle_calls=5,372`, `wall=191.85ms`).
   - `--binary -o out scene.fbs scene.json`: converted JSON to `scene.bin` (`220` B, `hle_calls=2,257`, `wall=168.99ms`).
   - `--json --raw-binary -o out scene.fbs -- out/scene.bin`: decoded `scene.bin` back to JSON matching `Entry767TestScene`, `version: 42`, `Sun`, `Lamp`, and `["m12", "flatbuffers", "linux"]` (`hle_calls=2,226`, `wall=164.41ms`).

3. **`libwebp` `1.6.0` (BSD-3-Clause, C MSVC + WIC: `cwebp.exe`, `dwebp.exe`, and utility binaries):**
   - Import coverage: `cwebp.exe` `98/98` (`hle=16`, `host=81`, `stub=1`, `unresolved=0`), `dwebp.exe` `100/100` (`hle=16`, `host=83`, `stub=1`, `unresolved=0`).
   - `--version`: `cwebp.exe -version` printed `1.6.0` / `libsharpyuv: 0.4.2` (`wall=136.38ms`); `dwebp.exe -version` printed `1.6.0` (`wall=117.34ms`).
   - `cwebp.exe` decoded a `128x96` PNG and BMP through AnotherLayer's WIC HLE (`windowscodecs.dll`) and encoded identical `894`-byte lossy WebP files (`Y-U-V-All-PSNR 46.61 41.49 44.83 44.97 dB`), a `586`-byte `-lossless` WebP from PNG, and a `964`-byte lossy WebP from raw I420 YUV (`-s 128 96`). (As on Windows, `cwebp.exe` built with WIC rejects PPM with `0x88982f50` because Windows WIC does not include a PPM codec.)
   - `dwebp.exe` decoded lossy `from_png.webp` -> `decoded.ppm` (`128 x 96`, `36,864` RGB bytes), lossless `from_png_ll.webp` -> `decoded_ll.ppm` (`EXACT_BYTE_MATCH: True` against the original `128x96` RGB pixels), and lossless `from_png_ll.webp` -> `decoded_ll.png` through WIC (`exit_code=0`, `hle_errors=0`).
   - Bonus `libwebp` utilities verified `exit_code=0`, `hle_errors=0`:
     - `webpinfo.exe` (`89/89` imports): inspected `from_png.webp` (`VP8`, `128x96`, Lossy) and `from_png_ll.webp` (`VP8L`, `128x96`, Lossless).
     - `webpmux.exe` (`89/89` imports): `-info from_png.webp` reported `Canvas size: 128 x 96`.
     - `webp_quality.exe` (`89/89` imports): estimated quality factor `84`.
     - `get_disto.exe` (`96/96` imports): compared `gradient.png` vs `from_png.webp` (`-psnr`).
   - Bundled `freeglut.dll` (MIT/X11) import coverage improved from `160/172` (`12` unresolved) to **`172/172` (`0` unresolved)** after `human_cpp_batch13.rs`.

4. **`shader-slang/slang` `v2026.24.2` (Apache-2.0, C++ MSVC multi-DLL compiler: `slangc.exe`):**
   - OS import coverage across all side-by-side DLLs: `slang.dll` `69/69`, `slang-compiler.dll` `148/148`, `slang-rt.dll` `95/95`, `slang-glslang.dll` `114/114`, `slang-glsl-module.dll` `95/95`, `slang-llvm.dll` `189/189` (all `unresolved=0`). `slangc.exe`'s 9 non-OS imports come from side-by-side `slang-compiler.dll`.
   - `-version`: printed `2026.24.2` (`hle_calls=3,781`, `hle_errors=0`, `wall=786.58ms`).
   - Multi-target shader compilation of `simple.slang` (vertex + fragment + constant buffer):
     - `-target spirv -entry vsMain -stage vertex -o simple_vs.spv` (`1,100` B, `magic=0x07230203`, `ver=0x00010500`, `gen=0x00280000`, `bound=52`, `wall=528.87ms`).
     - `-target spirv -entry fsMain -stage fragment -o simple_fs.spv` (`848` B, `magic=0x07230203`, `ver=0x00010500`, `gen=0x00280000`, `bound=30`, `wall=499.25ms`).
     - `-target spirv -entry vsMain -stage vertex -O3 -reflection-json simple_vs.reflect.json -o simple_vs_opt.spv` (`1,084` B, `bound=37`, plus `15,424` B reflection JSON, `wall=502.82ms`).
     - `-target spirv -entry fsMain -stage fragment -emit-spirv-via-glsl -o simple_fs_via_glsl.spv` (`976` B, dynamically loaded `slang-glslang.dll`, `ver=0x00010000`, `gen=0x0008000b`, `bound=34`, `wall=557.09ms`).
     - `-target glsl` (`615` B), `-target wgsl` (`590` B), `-target hlsl` (`738` B), and `-target spirv-asm`: all `exit_code=0`, `hle_errors=0`.

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch13.rs` (new, `13` exports):**
   - `msvcrt.dll` (`1`): `_putenv` (sandboxed validation without unsynchronized host process environment mutation; `ucrtbase.dll!_putenv` remains owned by `gui_apps_batch7.rs`).
   - `kernel32.dll` / `kernelbase.dll` (`1`): `BuildCommDCBA` (parses keyword `baud=... parity=... data=... stop=...` and positional `9600,n,8,1` forms into 28-byte Win32 `DCB`).
   - `user32.dll` (`4`): `ChangeDisplaySettingsExA` (sandboxed no-op returning `DISP_CHANGE_SUCCESSFUL`), `CopyRect`, `GetClassInfoA` (delegates to `GetClassInfoW` and preserves ANSI class name pointer), `ToAscii` (handles letters with Shift/CapsLock/Ctrl, digits with Shift, whitespace/control keys, and OEM punctuation).
   - `opengl32.dll` (`7`): `glBitmap`, `glEvalMesh2`, `glMap2d`, `glMapGrid2d`, `glNormal3d`, `glNormal3dv`, `glVertex3dv` (Linux `x86_64` ABI forwarding thunks resolving host `libGL` via `dlsym` with null-pointer guards and safe headless fallback).
   - Added `4` unit tests verifying classification/lookup of all exports, `_putenv`/`BuildCommDCBA` contracts, `user32`/OpenGL null-safety contracts, and `\\?\` prefix unwrapping with UNC/traversal rejection.
2. **`crates/al-hle/src/win64_os_ext/cli_batch2_ext.rs`:**
   - Unwrapped Win32 extended-length path prefixes (`\\?\` and `//?/`) in `CliBatch2State::resolve_host_path` before delegating to runtime hooks or VFS, matching `crt_gdi_ext.rs` and `al-runtime`'s path normalizer while keeping `\\?\UNC\...`, plain UNC/device paths, `\??\`, and `..` traversal strictly rejected.
3. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `human_cpp_batch13` in the module list, `classify_win64_os_symbol`, and `lookup_win64_os_export` (`msvcrt.dll`, `kernel32.dll`/`kernelbase.dll`, `user32.dll`, and `opengl32.dll` arms).

## Official Archives, Binaries, and Output SHA-256 Hashes

All files stayed strictly in `/tmp/al_test_767/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `protoc-37.1-win64.zip` | `3,697,139` B | `45c8ba4bd45cee831504da9a1bd410e5c50e3a48bf658553de5586071e7640c0` | `protocolbuffers/protobuf` `v37.1` (BSD-3-Clause) |
| `Windows.flatc.binary.zip` | `1,461,594` B | `941472ec6cddf8c08ffca6ad93d7b2894bfa58c57bac658ac3f059ecd148bb2f` | `google/flatbuffers` `v26.12.11` (Apache-2.0) |
| `libwebp-1.6.0-windows-x64.zip` | `4,106,264` B | `48886f506b21f62e4661f0f4cbfca19800897c385128e8902542d29a950c93f1` | `libwebp` `1.6.0` (BSD-3-Clause) |
| `slang-2026.24.2-windows-x86_64.zip` | `64,678,600` B | `fb138ece3d9d67ecd34006a19cd08e60e089e3bbe2fab6949f6ae7f09bada757` | `shader-slang/slang` `v2026.24.2` (Apache-2.0) |

### Key Binaries and Verified Outputs

- `protoc.exe`: `cbc01dc80d1e9435b2f1e9e4faafa89c1b001807b46eae5f3ebe0e876f7ef344`
- `flatc.exe`: `0aede4ad97bcb021ac4fca855e0c9dfb171e4fadfe12552b294947494a0d5e5d`
- `cwebp.exe`: `6a2f5cb5dce71366353ab1d9caf9c636e039f25703acfce1c148eed346f2f72a`
- `dwebp.exe`: `17c1488bf84b7834e9aa908bb40afd0be2e55d57567d210e96336c56bb6ae993`
- `slangc.exe`: `c5731f3f70a4fb75e1dce5962ab5931ff2f848b9c085d6849f898518b39e206c`
- `out/entity.pb.h` (`36,312` B): `130848babf014ef8648cf0252cb6a43bc74bc0d7c09ef42e31cb02456cf78352`
- `out/entity.pb.cc` (`38,507` B): `2c1ed631e523c8cfe50a1a2aa68faf2d283d74c09a3a4ca802679bb51fc3eb05`
- `out/entity.desc` (`1,010` B): `e9e4920cd8749e1f440466cbfd7bd5a00486dda8925e065018626677f71e7b40`
- `out/scene_generated.h` (`9,992` B): `dedd02e4ec4e276be148ea7e1e366540cdd3cc873f16d98ff29e9a02c6a750e2`
- `out/scene.bin` (`220` B): `c26778b3ffd97c75bd0b790b9d7b2c6e29f4c131870ec593414aa09695a76cd8`
- `out/scene.json` (`437` B): `0b7bffb7951e8a994eab88f634ccfc925eeff8f94facef4e7fcbc478933614a0`
- `from_png.webp` / `from_bmp.webp` (`894` B): `3be25c98c3799aa112cbe410af7b170b088a765a570b8c4a81153ca8b5fdf614`
- `from_png_ll.webp` (`586` B): `5d1509ae45124cfcb02cde6a0b91d745246ef50e4682bfdb25436b7090c8131a`
- `from_yuv.webp` (`964` B): `e6507fc239b76ee7d96be28d81361f839c64f32a99b97b99eea6308ef3401d5b`
- `decoded.ppm` (`36,878` B): `490e7a90dd2851aa1ee46e8854edfaf111e40219994a0022c09cc0c173d028dc`
- `decoded_ll.ppm` (`36,878` B, exact pixel match): `0328f71927a10dbf870d8335ecef34618faa453d9ef80db639bb9b617b20eeeb`
- `decoded_ll.png` (`37,028` B): `23e53d8171a660618bc5a39d1199bc7fe3ef5e1245b2e99ba647e4d3210c61e7`
- `simple_vs.spv` (`1,100` B): `b2a7329f5abdff005a142d0879466826316d8b6c50b111d58aa5c73b56104c29`
- `simple_fs.spv` (`848` B): `fb63e5ee595c13be31f1cbe8fe62ff32bd3eddae0be82cf03b55cd83c50ba805`
- `simple_vs_opt.spv` (`1,084` B): `8eb24a6d0aa8d6c193032e66337dbc6c415d64e44a9add2327b59e7976685d9d`
- `simple_fs_via_glsl.spv` (`976` B): `8036d17c04825764b793cb098e5fe88cb198b065bda73d3f5299de1f081736fd`
- `simple_fs.glsl` (`615` B): `3087949b79d5498d570d4ba59b5411b89b57fa419914649416dda3d07706d3eb`
- `simple_fs.wgsl` (`590` B): `837d067da9da8660e5daaea1860b4bd07833de470b766a452e78b19eacf9d455`
- `simple_fs.hlsl` (`738` B): `a28962e06ca432159829504fd77e82585bff16746580d3aaea74757e6469979f`
- `simple_vs.reflect.json` (`15,424` B): `86db27593a7d2b4e5995fc4da05d084fd1a0fa37c4e0c526fc9f251c9bbf50ae`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings, `1m 00s`; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch13`: passed (`4 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch13`: passed (`4 passed; 0 failed; 0 ignored; 0.02s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.05s`).
- `xtask policy --root D:\AnotherLayer-wt-767`: passed (`1489` files scanned).
- `xtask devlog-check --root D:\AnotherLayer-wt-767`: passed (`48` progress/trace files validated).
