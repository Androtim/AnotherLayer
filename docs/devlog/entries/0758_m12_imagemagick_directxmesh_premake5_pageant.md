# Entry #758: M12 Battle-Tested Windows C/C++ Apps (`ImageMagick`, `DirectXMesh meshconvert`, `Premake5`, `PuTTY`)

**Date:** 2026-12-23
**Branch:** `entry758-m12-imagemagick-directxmesh-premake5-pageant`
**Milestone:** M12 (App Compatibility)

## Summary

Tested four official, unmodified Windows x64 open-source releases (strictly permissive licenses, downloaded into `/tmp/al_test_758/` outside the repo) under `al-run` on Linux (WSL/WSLg). Added `29` missing Win64 exports in `crates/al-hle/src/win64_os_ext/human_cpp_batch11.rs` (`5` CRT exports and `24` wide-char `msvcp140.dll` iostream/streambuf exports) to bring `DirectXMesh meshconvert.exe` and `Premake5` to full end-to-end execution.

- **`ImageMagick 7.1.2-38 Q16-HDRI` (Apache-2.0, C/C++ imaging suite, `magick.exe`, built with Visual Studio 2026):**
  - Static inspection passed out of the box: `459/459` symbols covered across `15` DLLs (`native_forward=78`, `hle_implemented=376`, `hle_stubbed=5`, `unsupported=0`).
  - Live end-to-end runs all passed with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0` (exercising OpenMP heavily via `VCOMP140.DLL`, up to `664,755` calls):
    - `-version`: printed `ImageMagick 7.1.2-38 Q16-HDRI x64` with built-in delegates (`png`, `jpeg`, `webp`, `tiff`, `openexr`, `cairo`, `freetype`, `zlib`, `zstd`, etc.), `hle_calls=2,239`, `wall=9606.29ms`.
    - Synthesized `256x256` plasma PNG (`synth.png`, `351,165` B, `89504e470d0a1a0a`, `hle_calls=9,491`, `wall=2562.11ms`).
    - Resized to `128x128` and rotated 45 degrees (`rot.png`, `91,954` B, `hle_calls=7,641`, `wall=1973.78ms`).
    - Composited centered onto `synth.png` (`comp.png`, `261,966` B, `hle_calls=8,445`, `wall=2810.18ms`).
    - Converted to BMP (`comp.bmp`, `196,746` B, `424d...`, `wall=933.70ms`), JPEG (`comp.jpg`, `13,667` B, `ffd8ffe0...`, `wall=601.68ms`), and TGA (`comp.tga`, `196,626` B, `00000200...`, `wall=811.20ms`).
  - Visually inspected `synth.png` and `comp.png` via `read_file`: clean tomato-to-steelblue plasma gradient and sharp rotated diamond composite.
- **`Microsoft DirectXMesh meshconvert.exe` `dec2026` / `2026.12.15.2` (MIT, C++ 3D mesh converter):**
  - Initial run reported `27` unresolved imports: `_makepath_s`, `_wmakepath_s`, `iswprint`, and `24` wide-char `MSVCP140.dll` `basic_ostream<wchar_t>`, `basic_istream<wchar_t>`, `basic_ios<wchar_t>::clear`, and `basic_streambuf<wchar_t>` exports.
  - After adding `human_cpp_batch11.rs`, all three real Wavefront `.obj` conversions of a unit cube (`cube.obj`, no input normals) computed smooth normals, optimized the mesh (`20 vertices, 12 faces`), and exited cleanly with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, and `live_com_leaked=0`:
    - `cube.sdkmesh`: `10,432` B (`magic=0x65`), `hle_calls=455`, `wall=214.67ms`.
    - `cube.vbo`: `720` B (`20` vertices, `36` indices), `hle_calls=415`, `wall=223.75ms`.
    - `cube_opt.obj`: `933` B (contains `v`, `vt`, computed unit-length `vn`, and indexed `f v/vt/vn` faces), `hle_calls=985`, `wall=235.20ms`.
- **`Premake5 v5.0.0` (BSD-3, C + Lua project generator, `premake5.exe`):**
  - Initial run reported `2` unresolved imports: `api-ms-win-crt-stdio-l1-1-0.dll!_mktemp` and `api-ms-win-crt-stdio-l1-1-0.dll!_wtmpnam`.
  - After adding both in `human_cpp_batch11.rs`, all workloads exited with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, and `live_com_leaked=0`:
    - `--version`: printed `premake5 (Premake Build Script Generator) 5.0.0`, `hle_calls=38,794`, `wall=392.08ms`.
    - `vs2022`: generated valid Visual Studio 17 (`Format Version 12.00`) `SampleEngine.sln` (`1,304` B), `CoreLib.vcxproj` (`4,547` B), and `SandboxApp.vcxproj` (`4,197` B), `hle_calls=107,659`, `wall=681.93ms`.
    - `gmake`: generated valid GNU Make `Makefile` (`1,302` B), `CoreLib.make` (`3,069` B), and `SandboxApp.make` (`3,053` B), `hle_calls=87,596`, `wall=562.86ms`.
- **`PuTTY Release 0.85` (MIT, Chiark official win64 binaries: `pageant.exe`, `puttygen.exe`, `psftp.exe`):**
  - Static inspection passed out of the box for all three (`pageant.exe`: `202/202`, `puttygen.exe`: `186/186`, `psftp.exe`: `157/157`, all `unsupported=0`).
  - `pageant.exe --keylist`: rendered the native Win32 `Pageant Key List` dialog and captured `pageant.png` (`1,054,488` B). Visually inspected via `read_file`: title bar, key list box, `Fingerprint type:` `SHA256` combobox, `Add Key`, `Add Key (encrypted)`, disabled `Re-encrypt`/`Remove`, and `Close` button all rendered cleanly. Note: the dialog waits interactively for `Close` in its message loop, so the headless run hit the 20s timeout after capturing the window.
  - `puttygen.exe`: rendered the native Win32 `PuTTY Key Generator` dialog and captured `puttygen.png` (`706x548`, `1,161,365` B, `non_black_px=386829`, `sha256=e5a9c4f2b845c703d92934137fdbfeb1bafffa472ae2e90409da23e90cba7037`), exited via `ExitProcess` (`exit_code=1`, `hle_calls=2,216`, `hle_errors=0`, `wx_violations=0`, `wall=756.07ms`). Visually inspected via `read_file`: `Key`, `Actions`, and `Parameters` group boxes, buttons, `RSA` radio selection, and `2048` bits box all rendered crisply.
  - `psftp.exe -V` and `-h`: printed release/usage text and exited cleanly (`exit_code=0`, `hle_calls=1,588`, `hle_errors=0`, `wx_violations=0`, `wall=672.11ms`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch11.rs` (new):**
   - `ucrtbase.dll` / `msvcrt.dll` (`5` exports): `_makepath_s`, `_wmakepath_s`, `iswprint` (delegating to `cli_batch7_ext::hle_crt_iswprint_l`), `_mktemp`, and `_wtmpnam` (using a lock-free `AtomicU16` static buffer when called with `NULL`).
   - `msvcp140.dll` (`24` exports): `basic_ostream<wchar_t>` ctor/dtor/`_Osfx`/`flush`/`put`/`operator<<(unsigned int)`/`operator<<(float)`/manipulator `operator<<`, `basic_ios<wchar_t>::clear`, `basic_streambuf<wchar_t>` `_Lock`/`_Unlock`/`imbue`/`setbuf`/`sync`/`sputc`/`sputn`/`uflow`, and `basic_istream<wchar_t>` `peek`/`putback`/`getline`/`ignore`/`operator>>(int&)`/`operator>>(float&)`/`seekg(fpos<_Mbstatet>)`.
   - Added `3` unit tests covering resolution and classification of all `29` exports, CRT path/temp/`iswprint` behavior, and wide-char iostream parsing/formatting on real `.obj` tokens.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `human_cpp_batch11` in the module list, `classify_win64_os_symbol`, and the `msvcrt.dll`/`ucrtbase.dll` and `msvcp140.dll` arms of `lookup_win64_os_export`.

## Official Archives and Binaries

All files were downloaded into `/tmp/al_test_758/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `ImageMagick-7.1.2-38-portable-Q16-HDRI-x64.7z` | `12,333,276` B | `709ceb8d7284812a6f0cf9ab233467271a8e5ed8915cb5383afe91e4fd1da320` | `ImageMagick/ImageMagick` `7.1.2-38` (Apache-2.0) |
| `meshconvert.exe` | `267,584` B | `a384907b34459e35f5a0c7a208e256b2ba789fbc73d7f0887eea2a248aaa3660` | `microsoft/DirectXMesh` `dec2026` (MIT) |
| `premake-5.0.0-windows.zip` | `642,927` B | `15e63506eed5dfd526b96c8e957a7feff2be6cfe70f46e353bfe4813b82e2fdc` | `premake/premake-core` `v5.0.0` (BSD-3) |
| `pageant.exe` | `933,000` B | `3bd76b57fcd09acc948268c753ea2077b0c557ca435323301a9b572661f98ecd` | Chiark PuTTY `Release 0.85` (MIT) |
| `puttygen.exe` | `1,011,856` B | `caa8870591712c44dcc76a639ae6723c62167eab6c4f1cb436b3a05d61741302` | Chiark PuTTY `Release 0.85` (MIT) |
| `psftp.exe` | `1,053,336` B | `3930ec27082481ea955890202f19b4cb34310fa872888064cbed4a2dd16ffe6d` | Chiark PuTTY `Release 0.85` (MIT) |

### Key Extracted Binaries

| Binary | SHA-256 | Static Imports |
| :--- | :--- | :---: |
| `magick.exe` | `14fc555bab302f398e4b954a4a4d7590dca6b6def6f5e48ff9c5ee84485c327a` | `459/459` (`unsupported=0`) |
| `meshconvert.exe` | `a384907b34459e35f5a0c7a208e256b2ba789fbc73d7f0887eea2a248aaa3660` | `186/186` (`unsupported=0`) |
| `premake5.exe` | `47526875051de294f4ac5bef975c97cef50699c6537a7ebd9e20743090510b04` | `296/296` (`unsupported=0`) |
| `pageant.exe` | `3bd76b57fcd09acc948268c753ea2077b0c557ca435323301a9b572661f98ecd` | `202/202` (`unsupported=0`) |
| `puttygen.exe` | `caa8870591712c44dcc76a639ae6723c62167eab6c4f1cb436b3a05d61741302` | `186/186` (`unsupported=0`) |
| `psftp.exe` | `3930ec27082481ea955890202f19b4cb34310fa872888064cbed4a2dd16ffe6d` | `157/157` (`unsupported=0`) |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 06s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 03s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`589 passed; 0 failed; 0 ignored; 10.61s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- `xtask policy --root D:\AnotherLayer-wt-758`: `PASS` (`1454` files scanned).
- `xtask devlog-check --root D:\AnotherLayer-wt-758`: `PASS` (`48` progress/trace files validated).
