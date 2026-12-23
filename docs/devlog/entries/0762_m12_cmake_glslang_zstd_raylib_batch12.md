# Entry #762: M12 CMake, glslang, zstd, DirectXTex, and Compressonator Batch 12

**Date:** 2026-12-23
**Branch:** `entry762-m12-cmake-glslang-zstd-raylib-batch12`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and tested official, unmodified Windows x64 open-source C/C++ releases (strictly permissive licenses: BSD-2, BSD-3, Apache-2.0, MIT; stored strictly in `/tmp/al_test_762/` outside the repo) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Added `88` missing Win64 exports in `crates/al-hle/src/win64_os_ext/human_cpp_batch12.rs` across `15` DLL groups (`ucrtbase`/`msvcrt`, `d3d12` ordinals, `imagehlp`, `netapi32`, `kernel32`, `gdi32`, `user32`, `winmm`, `ws2_32` `#101`, `shlwapi` `#219`, `ole32`, `oleaut32` ordinals, `mfplat`, `msvcp140`, and `concrt140`).

### Live-Verified End-to-End (exit_code=0, hle_errors=0, wx_violations=0, live_com_leaked=0)

1. **`Kitware/CMake` `v4.5.2` (BSD-3-Clause, C++ MSVC: `cmake.exe`, `ctest.exe`, and the companion packaging binary):**
   - Import coverage: `cmake.exe` `369/369` (`hle=38`, `host=322`, `stub=9`), `ctest.exe` `376/376`, companion packaging binary `371/371` (all `unresolved=0`).
   - All three `--version` invocations exited `0` (`wall=654.63ms`, `1983.16ms`, `4610.44ms`).
   - Configured a real `CMakeLists.txt` project (`-S fixtures/cmake_proj -B out/cmake_cfg -G Ninja -DCMAKE_MAKE_PROGRAM=ninja/ninja.exe`), generating `build.ninja` (`4,987` B), `marker.txt` (`50` B), and `generated_config.h` (`AL_BATCH_ID 762`, `AL_SUM_VAL 150`, `AL_ITEM_COUNT 5`, SHA-256 `82c76d22...38acccc1`). Stats: `hle_calls=34,253`, `hle_errors=0`, `wall=1932.62ms`.
   - `-E sha256sum` matched host SHA-256 on both `generated_config.h` and `marker.txt` (`hle_calls=4,789`, `wall=382.12ms`).
   - `-E tar cf`, `-E tar tf`, and `-E tar xf proj.tar` into a brand-new empty directory (with no pre-created subdirectories) all exited `0` with byte-exact SHA-256 round-trip parity (`1d03c610...` and `6ec46fed...`), confirming the `ERROR_PATH_NOT_FOUND` fix in the runtime works end-to-end.
   - Note: extracting `../cmake/proj.tar` from a nested working directory fails by design because `al-run` sandboxes the VFS root to the current working directory.

2. **`KhronosGroup/glslang` `16.7.0` (BSD-3-Clause / Apache-2.0, C++ MSVC: `glslang.exe`):**
   - Note: the official `glslang-16.7.0-windows-x86_64-release.zip` ships `glslang.exe` (which replaces `glslangValidator.exe`).
   - Import coverage: `242/242` (`hle=10`, `host=232`, `unresolved=0`).
   - `--version`: printed `Glslang Version: 11:16.7.0`, `GLSL Version: 4.60`, `SPIR-V Version 0x00010600` (`hle_calls=2,032`, `wall=223.17ms`).
   - Compiled four real shaders to SPIR-V (`-V`) and verified every header in Python (`magic=0x07230203`, `ver=0x00010000`, `gen=0x0008000b` Khronos Tool ID 8 rev 11):
     - `pbr.vert` -> `pbr.vert.spv` (`2,336` B, `bound=73`, `hle_calls=120,898`, `wall=757.42ms`).
     - `pbr.frag` -> `pbr.frag.spv` (`2,504` B, `bound=92`, `hle_calls=121,103`, `wall=758.56ms`).
     - `prefix_blur.comp` -> `prefix_blur.comp.spv` (`2,336` B, `bound=93`, `hle_calls=121,082`, `wall=1503.60ms`).
     - `simple.hlsl` (`-D -V -e PSMain -S frag`) -> `simple_hlsl.frag.spv` (`1,300` B, `bound=93`, `hle_calls=44,548`, `wall=1851.14ms`).

3. **`facebook/zstd` `v1.6.0` (BSD-3-Clause, C MinGW-w64: `zstd.exe`):**
   - Import coverage: `113/113` (`hle=14`, `host=99`, `unresolved=0`).
   - `--version`: printed `*** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***` (`hle_calls=20`, `wall=298.94ms`).
   - Compressed a deterministic `2,097,152` B mixed text/random payload (`sha256: 61288b40bd7f531348af74fc22a976405ece7310f3ffe683048db54b59a4b9da`) with `-3`, `-19`, and multithreaded `-T4` (`50.04%` ratio, ~1.00 MiB output).
   - Ran `-t` integrity check and `-d` decompression on all three archives; all three restored bytes matched the exact input SHA-256.

4. **`microsoft/DirectXTex` `dec2026` / `2026.12.15.2` (MIT, C++ MSVC: `texdiag.exe`, `texassemble.exe`):**
   - Import coverage: `texdiag.exe` `165/165` (`hle=10`, `host=154`, `stub=1`), `texassemble.exe` `163/163` (`hle=10`, `host=152`, `stub=1`), both `unresolved=0`.
   - `texdiag.exe info` and `analyze` on a synthetic `64x64` 32-bit TGA (`al_test_64.tga`, `16,402` B) exited `0` with real pixel statistics (`Min`, `Avg`, `Max`, `Variance`, `Std Dev`, `Luminance=0.935294`).
   - `texassemble.exe cube` assembled 6 faces into `al_cubemap.dds` (`98,432` B, `DDS `, `64x64`, `caps2=0xfe00`, verified via `texdiag.exe info` showing `arraySize=6`, `dimension=Cube`, `pixel size=96 KB`).
   - `texassemble.exe array` assembled 2 slices into `al_array.dds` (`32,916` B, `DDS `, `64x64`, `2DArray`).
   - Known real findings logged for follow-up: `texdiag.exe info` on `.bmp` returned `0x80004001` (`E_NOTIMPL`, WIC path) and `texdiag.exe diff` faulted with a null read at `texdiag.exe+0x24584` (`EXCEPTION_ACCESS_VIOLATION`).

5. **Bonus Verified Native C Tools (all `exit_code=0`, `hle_errors=0`, `unresolved=0`):**
   - `lz4.exe` `v1.11.1` (BSD-2-Clause, `122/122` imports): compressed `2,097,152` B to `1,061,443` B (`50.61%`, `wall=102.79ms`) and decompressed with exact SHA-256 match.
   - `brotli.exe` `v1.2.1` (MIT, `67/67` imports): `-q 4` round-trip with exact SHA-256 match (`wall=168.94ms` / `126.27ms`).
   - `xxhsum.exe` `v0.8.4` (BSD-2-Clause, `74/74` imports): hashed `payload_2m.bin` -> `89a262d2f3157aa8` (`wall=115.97ms`).

### Bonus Bring-Up: `GPUOpen-Tools/compressonator` `V4.6.0` (MIT, AMD C++ Texture Compressor)

- Before `human_cpp_batch12.rs`, `compressonatorcli.exe` (`401` imports) and its side-by-side DLL closure (`Qt5Core.dll`, `Qt5Gui.dll`, `dxcompiler.dll`, `dxil.dll`, `ktx.dll`, `opencv_world420.dll`) failed before launch with `88` missing OS/CRT/MSVCP140/ConcRT imports (note: `Qt5Gui.dll` had `0` non-`Qt5Core` missing imports).
- After adding `human_cpp_batch12.rs`, `compressonatorcli.exe` loaded all bundled side-by-side DLLs and ran cleanly into `main()` (`hle_calls=12,769`, `hle_errors=0`, `wx_violations=0`, `live_com_leaked=0`, `wall=1513.28ms`).
- Execution then stopped cleanly on AMD's own Authenticode self-check (`DLL integrity check failed: 29 invalid signature(s), 29 suspicious file(s)` via `wintrust.dll=64`), because `wintrust_ext.rs` intentionally returns `TRUST_E_NOSIGNATURE` offline without a full PKCS#7/root-store verifier. Every bundled DLL checked (`Qt5Core.dll`, `dxcompiler.dll`, `ktx.dll`, `opencv_world420.dll`) carries a real `11,528-11,536` B Authenticode security directory. We intentionally did NOT bypass `WinVerifyTrust`.

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch12.rs` (new, `88` exports):**
   - `ucrtbase.dll` / `msvcrt.dll` (`9`): `_dupenv_s`, `_recalloc`, `_wsopen_dispatch` (delegating to `cli_batch17_ext::hle_crt_wsopen_s`), `_wgetdcwd`, `_wgetenv_s`, `_get_tzname`, `set_terminate`, `_tempnam`, `ldiv`.
   - `d3d12.dll` (`2`): `#101` (`D3D12CreateDevice`, returns `S_FALSE` on NULL `ppDevice` probe, `E_NOTIMPL` otherwise), `#102` (`D3D12GetDebugInterface`, returns `E_NOINTERFACE`).
   - `imagehlp.dll` (`4`): `ImageDirectoryEntryToData`, `ImageRvaToVa`, `MapAndLoad`, `UnMapAndLoad` (real PE32/PE32+ header and section parser).
   - `netapi32.dll` (`1`): `NetShareEnum` (privacy-safe offline empty share list; also clears `cmake-gui.exe`'s missing import).
   - `kernel32.dll` / `kernelbase.dll` (`2`): `IsBadWritePtr`, `GetCurrencyFormatW`.
   - `gdi32.dll` (`1`): `SetDIBColorTable`.
   - `user32.dll` (`3`): `CharNextExA`, `GetClassLongPtrA`, `SubtractRect`.
   - `winmm.dll` (`2`): `timeSetEvent`, `timeKillEvent`.
   - `ws2_32.dll` (`1`): `#101` (delegating to `cli_batch5_ext::WSAAsyncSelect`).
   - `shlwapi.dll` (`1`): `#219` (delegating to `godot_batch5::QISearch`).
   - `ole32.dll` (`1`): `StgCreateDocfile`.
   - `oleaut32.dll` (`5`): `#12` (`VariantChangeType`), `#200` (`GetErrorInfo`), `#201` (`SetErrorInfo`), `#202` (`CreateErrorInfo`), `#417` (`OleCreatePropertyFrame`). All ordinals verified directly against `System32` PE export tables.
   - `mfplat.dll` (`1`): `MFFrameRateToAverageTimePerFrame` (`u128` overflow-safe rounding).
   - `msvcp140.dll` (`32`): `wcout` singleton, `basic_ostream<wchar_t>` `<< u64`/`i32`, `codecvt<wchar_t,char,_Mbstatet>` ctor/dtor, `_Locimp_Addfac`, `_New_Locimp`, `_Execute_once`, `_Throw_future_error`, `basic_iostream<wchar_t>` ctor/dtor, `basic_istream<char>` `>> bool`/manipulator, `basic_ostream<char>` `<< long`/`ulong`/`seekp`, `basic_ios<wchar_t>`/`basic_ios<char>`/`ios_base` vtables, `__ExceptionPtr*` (`8` exports), `_Ios_base_dtor`, `basic_streambuf<wchar_t>::_Pninc`, `basic_streambuf<char>::pubsetbuf`, `_Dtest`, `_Exp`.
   - `concrt140.dll` (`23`): `_Cancellation_beacon`, `SchedulerPolicy`, `_StructuredTaskCollection` (executes `_UnrealizedChore` synchronously so parallel loops compute real results), `_Context`, `CurrentScheduler`, `Scheduler`, `_SpinWait`, `_Trace_ppl_function`, `_UnderlyingYield`, `Free`, `PPLParallelForEventGuid`, `VirtualProcessorId`.
   - Added `3` unit tests covering classification/resolution of all `88` exports, CRT/Win32/OLE/math contracts, and PE helpers/`_Execute_once`/`_StructuredTaskCollection`/`exception_ptr`.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `human_cpp_batch12` in the module list, `classify_win64_os_symbol`, and `lookup_win64_os_export` (including new `concrt140.dll` and `d3d12.dll` arms).

## Official Archives, Binaries, and Output SHA-256 Hashes

All files stayed strictly in `/tmp/al_test_762/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `cmake-4.5.2-windows-x86_64.zip` | `56,586,402` B | `146cb18047db605762c0ac1297fc52236d6d03ac0b866a40bbd680534d96d01d` | `Kitware/CMake` `v4.5.2` (BSD-3-Clause) |
| `glslang-16.7.0-windows-x86_64-release.zip` | `12,715,291` B | `33ac52645145fe2f31f4d7bd451d9b5b8843a38d43efb8945aab49cc9fe28ae1` | `KhronosGroup/glslang` `16.7.0` (BSD-3/Apache-2.0) |
| `zstd-v1.6.0-win64.zip` | `1,560,495` B | `d1b4337932739f4dca65c9e98517d1dc6724d6f378dfff2ebb0ead81b9e6d4f2` | `facebook/zstd` `v1.6.0` (BSD-3-Clause) |
| `texdiag.exe` / `texassemble.exe` | `310,616` / `329,544` B | DirectXTex `dec2026` | `microsoft/DirectXTex` `dec2026` (MIT) |
| `compressonatorcli-4.6.0-win64.zip` | `76,277,221` B | `6fb42c9b7de0bd0f626bea8a17975a343f3cde7a5ef57a754582eb59b18543d5` | `GPUOpen-Tools/compressonator` `V4.6.0` (MIT) |
| `lz4_win64_v1_11_1.zip` | `336,455` B | `60eb63e00f83fc9613f16cc05cb198f91b41acf903e9092e98b4a7de9ac9783b` | `lz4/lz4` `v1.11.1` (BSD-2-Clause) |
| `brotli-x64-windows-static.zip` | `370,564` B | `9556acc3223662402cbc5b1a3fa3c4328badf231a7ed1be7128fc6750207188e` | `google/brotli` `v1.2.1` (MIT) |
| `xxhsum_win64_v0_8_4.zip` | `180,231` B | `58e3dcb7063eb3829418453702556cdb2b52e7c9082215fcd4e9135fabbd4ed9` | `Cyan4973/xxHash` `v0.8.4` (BSD-2-Clause) |

### Key Binaries and Verified Outputs

- `cmake.exe`: `b361b6cd4a59fbc81066214c286e22bdef04baafb29d942aa66620d3a17c11ae`
- `ctest.exe`: `573b1c7272e839f01fd0cbaaac812f64206aaa9f822bb23c4895606b8b167ef0`
- Companion packaging binary (`4.5.2`): `fb77b94b8855855627cb458bd5742f4e0225e02215e592bef4a10c3a615cd4d2`
- `glslang.exe`: `df70126aa068f81fcd6e09103465e558d440756d9aeddf7195c57ad077685d66`
- `zstd.exe`: `9bcb7c177aeac2cac5855683281af2dad59485bb45a43bea1e7716684ae2b408`
- `compressonatorcli.exe`: `9e3b1ef89a57c85b194cf45a86d2c22013fb7a4ba0cf0aa487224e9faa44aebc`
- `out/cmake_cfg/generated_config.h`: `71fb6fa1a4332f824bf5e15c8b186aab7d80edc2b4614cab8aa96315e1afb77a`
- `out/cmake_cfg/build.ninja`: `673d4943a032217b7a4ba1a1f61ae7d1a0d6ea696a6306b4797ee4e52455bc1e`
- `out/glslang/pbr.vert.spv` (`2,336` B): `83b1aeb1f54835ea6fcd8c9f2c51146fb0b2e0a52c98e165b72a428d4e49c9d9`
- `out/glslang/pbr.frag.spv` (`2,504` B): `e9f4edc80b2e94ff39e958c2886384421f1bbf9a11e9522d1a0519eac11f25f3`
- `out/glslang/prefix_blur.comp.spv` (`2,336` B): `6d536b62aebab89d9f308bf4535366f3d2a6a6b60d0e8b1361c48590201fd437`
- `out/glslang/simple_hlsl.frag.spv` (`1,300` B): `934dfc107280ce87229fc79c6056e759d7404c1ed21f2e52dfe1b44037460f60`
- `fixtures/zstd/payload_2m.bin` (`2,097,152` B): `61288b40bd7f531348af74fc22a976405ece7310f3ffe683048db54b59a4b9da`
- `out/zstd/rt_{3,19,t4}.bin`: `61288b40bd7f531348af74fc22a976405ece7310f3ffe683048db54b59a4b9da` (exact match)
- `out/dtex/al_cubemap.dds` (`98,432` B): `4826d8dcb883d7c431bc86bcae3e00187281a42e009e1c0064f2fa838b3a750c`
- `out/dtex/al_array.dds` (`32,916` B): `acb089cace74c1aae39469fa28ee62fcdea446ff72137097e3ac0ea953f5d1f7`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings, `1m 01s`; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch12`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `43.83s`).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch12`: passed (`3 passed; 0 failed; 0 ignored; 0.32s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed`).
- `xtask policy --root D:\AnotherLayer-wt-762`: passed.
- `xtask devlog-check --root D:\AnotherLayer-wt-762`: passed.
