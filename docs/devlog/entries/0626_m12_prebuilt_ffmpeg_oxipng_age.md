# Entry #626: M12 Official Prebuilt Win64 Media & Systems Binaries (`ffmpeg`, `oxipng`, `age`)

**Date:** 2026-12-22
**Branch:** `entry626-m12-prebuilt-ffmpeg-oxipng-age`
**Milestone:** M12 (App Compatibility)

## Summary

Wave 91 ran official unmodified Windows x86_64 release binaries from three different compiler and runtime ecosystems directly under `al-run --exec` on Linux with zero recompilation: `ffmpeg.exe` (`n9.1` BtbN Win64 C/GCC GPL, both shared 7-DLL and static builds), `oxipng.exe` (`v10.2.1` Rust MSVC), and `age.exe` (`v1.4.0` Go, plus its companion identity generator binary). All downloads, outputs, logs, trace JSON files, and PNG captures stayed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w91_626/`.

| Tool | Release | Runtime / Compiler | License | Binary Size | SHA-256 | PE64 Stats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ffmpeg.exe` (shared) | `n9.1-55-g7b14643730` Win64 | C (GCC 16.2 MinGW-w64) + 7 DLLs | GPL-3.0 | `575,488` B | `d30d9530ebee73a88ed2863d45070749037acfa1614906912ed99370a922d4ea` | 11 sections, 24 reloc blocks (`1,238` entries), 1 TLS callback, 794 `.pdata` entries, 7 FFmpeg DLLs (`190` MB total) |
| `ffmpeg.exe` (static) | `n9.1-55-g7b14643730` Win64 | C (GCC 16.2 MinGW-w64) | GPL-3.0 | `171,890,176` B | `415a48275bf466346598808e729beb19bf6de2c7c8f89813afca0bd609fcfa79` | 12 sections, 2,782 reloc blocks (`239,138` entries), 4 TLS callbacks, 153,890 `.pdata` entries, 46 DLLs, 1,029 imports (`unresolved=0`, `100.0%`) |
| `oxipng.exe` | `v10.2.1` Win64 | Rust (MSVC) | MIT | `991,744` B | `35ae3980ab831af64f4aecc98f69b81bfa146fa750a61d17ebbb12520128cbc8` | 5 sections, 11 reloc blocks (`488` entries), 0 TLS callbacks, 829 `.pdata` entries, 94 imports (`unresolved=0`, `100.0%`) |
| `age.exe` | `v1.4.0` Win64 | Go | BSD-3-Clause | `7,209,984` B | `9524968f96e3295ff5366c722aa60270e6833f3e4f6886660558fba34fc377a7` | 16 sections, 118 reloc blocks (`20,168` entries), 0 TLS callbacks, 3,936 `.pdata` entries, 48 imports (`unresolved=0`, `100.0%`) |
| `age` identity generator | `v1.4.0` Win64 | Go | BSD-3-Clause | `4,366,336` B | `79a2c0a7be8146525a883ce1e2614289f158bc33607e4d5d7f9b4cad6056ef43` | 16 sections, 81 reloc blocks (`13,452` entries), 0 TLS callbacks, 2,427 `.pdata` entries, 48 imports (`unresolved=0`, `100.0%`) |

## Key Fixes Landed (`crates/al-hle/src/win64_os_ext/`)

Zero external crates were added, and only `crates/al-hle/src/win64_os_ext/human_cpp_batch8.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, and this devlog were modified.

1. **Added 39 missing FFmpeg 9.1 Win32 / UCRT / COM / Crypto / GDI / Uniscribe / VfW imports in `human_cpp_batch8.rs` (wired in `mod.rs`):**
   - Running the unmodified shared FFmpeg 9.1 suite (`ffmpeg.exe` plus `avcodec-63.dll`, `avdevice-63.dll`, `avfilter-12.dll`, `avformat-63.dll`, `avutil-61.dll`, `swresample-7.dll`, and `swscale-10.dll`) and static `ffmpeg.exe` surfaced 39 missing symbols across 13 DLLs:
     - `avicap32.dll`: `capCreateCaptureWindowA`, `capGetDriverDescriptionA` (headless capture boundary).
     - `advapi32.dll`: `GetCurrentHwProfileW` (sandboxed `HW_PROFILE_INFOW` matching `GetCurrentHwProfileA`).
     - `kernel32.dll` / `kernelbase.dll`: `GetComputerNameA`, `Wow64DisableWow64FsRedirection`, `Wow64RevertWow64FsRedirection`.
     - `ucrtbase.dll` / `msvcrt.dll`: `_ui64toa_s`, `strtoumax`, `wctomb`, `_mbsrchr`, `wcsspn`, `_ftime64_s`, `_time32`, `_fflush_nolock`, `_sopen`, `_wsopen`, `_wcreat`, `_wfreopen`, `_wtmpnam_s`, `_wspawnvp`, `_wspawnvpe`.
     - `crypt32.dll`: `CertCreateSelfSignCertificate`, `CertStrToNameA`, `CryptEncodeObjectEx`.
     - `gdi32.dll`: `AddFontMemResourceEx`, `RemoveFontMemResourceEx`, `GetDIBColorTable`.
     - `ncrypt.dll`: `NCryptImportKey`.
     - `ole32.dll`: `CoAllowSetForegroundWindow`, `OleLoadFromStream`, `OleSaveToStream`.
     - `oleaut32.dll`: `OleCreatePropertyFrame`.
     - `secur32.dll` / `sspicli.dll`: `SetContextAttributesA`.
     - `shlwapi.dll`: `StrRetToStrW` (decodes `STRRET_WSTR`, `STRRET_OFFSET`, and `STRRET_CSTR` into `CoTaskMemAlloc` memory).
     - `user32.dll`: `DrawIcon`.
     - `usp10.dll`: `ScriptFreeCache`, `ScriptItemize`, `ScriptShape`, `ScriptPlace`.
   - With those 39 imports in place, static `ffmpeg.exe` reached **100.0% import coverage** (`46 DLLs, 1,029 symbols, unsupported=0`), and both shared and static builds executed cleanly under `al-run --exec`.
2. **Delegated `_sopen`, `_wsopen`, and `_wcreat` to `cli_batch8_ext::hle_crt_wopen`:**
   - On the first FFmpeg media encode run, `ffmpeg.exe` initialized `libx264` and `aac` cleanly but failed with `muxer does not support non seekable output` / `Bad file descriptor` (`-9` / `EBADF`) because those three CRT open helpers initially returned `-1`.
   - Forwarding `_sopen`, `_wsopen`, and `_wcreat` straight to `cli_batch8_ext::hle_crt_wopen` connected them to `al-runtime`'s active CRT file descriptor table, unblocking seekable MP4 muxing, PNG frame extraction, and WAV/FLAC audio transcoding immediately.

## Workload Results

### 1. FFmpeg `n9.1` (Official BtbN Win64 GPL, Shared 7-DLL & Static)

| Command | Result | Details |
| :--- | :--- | :--- |
| Shared `ffmpeg.exe -version` | PASS (`exit_code=0`) | Loaded all 7 FFmpeg DLLs (`190` MB); `8,441` HLE calls, `hle_errors=0`, `wx_violations=0`, `rows_lost=0` |
| Static `ffmpeg.exe -version` | PASS (`exit_code=0`) | `1029/1029` imports covered (`unresolved=0`); `6,598` HLE calls, `hle_errors=0`, `wx_violations=0`, `wall=3074.34ms` |
| `ffmpeg.exe -hide_banner -formats` | PASS (`exit_code=0`) | Listed full demuxer/muxer catalog; `9,273` HLE calls, `hle_errors=0` |
| `ffmpeg.exe -hide_banner -codecs` | PASS (`exit_code=0`) | Listed full codec catalog; `11,208` HLE calls, `hle_errors=0` |
| `testsrc2` (`640x360`, 30 fps, 2 s) + `sine` (`48 kHz`, 2 s) -> `test.mp4` (`libx264` + `aac`) | PASS (`exit_code=0`) | `509,269` B (`60` frames, `1894.84 kb/s` H.264 + `128 kb/s` AAC, `2.19x` realtime), SHA-256 `69e903137d14b0b366efd7568e265a66e40fd8bffe3023a653690800a64b1611`; `31,123` HLE calls, `hle_errors=0` |
| `test.mp4` (`-ss 0.8 -update 1 -frames:v 1`) -> `frame.png` | PASS (`exit_code=0`) | `49,590` B (`640x360` RGB24), SHA-256 `dfd42f3a88a41f91832eb0f121b2cd6eac01a2dd506066ff0a77cfc2c90332f0`; `22,674` HLE calls, `hle_errors=0` |
| `test.mp4` -> `audio.wav` (`pcm_s16le`, `48 kHz`, mono) | PASS (`exit_code=0`) | `192,078` B (`2.00` s at `27.1x` realtime), SHA-256 `0a3ae00c2ac273b3f5ed21a4a97a2a12062d0bf3cef9a612c49ea1dfc19a08b0`; `16,585` HLE calls, `hle_errors=0` |
| `test.mp4` -> `audio.flac` (`flac`, `48 kHz`, mono, 24-bit) | PASS (`exit_code=0`) | `130,032` B (`2.00` s at `24.7x` realtime), SHA-256 `8b5c88803e6ff7a66adf0475e9a3b9c946b2c02f9e06a5a8774c8a556786a272`; `16,890` HLE calls, `hle_errors=0` |

Visual inspection of `frame.png` and `frame_opt.png` confirmed sharp RGB/CMY color bars, crisp `00:00:00.800` / frame `24` overlay, smooth diagonal rainbow sweep, intact animated square dots, clean checkerboard noise block, and zero stride or channel-swap artifacts.

### 2. `oxipng.exe` (`v10.2.1` Win64, Rust MSVC)

Zero code changes were needed for `oxipng.exe` (`wx_violations=0`, `hle_errors=0`, `rows_lost=0`, `live_com_leaked=0`).

| Input | Flags | Input Size | Output Size | Reduction | Pixel Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `--version` | `--version` | N/A | N/A | N/A | PASS (`oxipng 10.2.1`, `714` HLE calls, `exit_code=0`) |
| `frame.png` (FFmpeg H.264 decode) | `-o 4 --threads 2` | `49,590` B | `41,888` B | `15.53%` smaller | Exact RGB match (`raw_sha256=1aabde86c5c3f9ff9549052490fab370e482f7571d58c7acb735837e6ec14145`); `24,297` HLE calls, `wall=406.88ms` |
| `synth_rgb.png` (`512x384` RGB, zlib level 1) | `-o 4 --threads 2` | `148,375` B | `4,000` B | `97.30%` smaller | Exact RGB match (`raw_sha256=31fa75f0b01f9e30889da72a2447a3dd79d4b95b426d7a0f17326a83311b857d`); `25,726` HLE calls, `wall=5000.32ms` |

### 3. `age.exe` (`v1.4.0` Win64, Go)

Zero code changes were needed for `age.exe` or its companion identity generator (`wx_violations=0`, `hle_errors=0`, `rows_lost=0`, `live_com_leaked=0`). Deterministic `65,536`-byte mixed text + binary payload SHA-256: `46f33020e0f0cda6cb01e7a47a9078cad76a76b02f828391af2803eee0fbeb0b`.

| Workflow | Result | Details |
| :--- | :--- | :--- |
| `age.exe --version` | PASS (`exit_code=0`) | Printed `v1.4.0`; `310` HLE calls, `wall=289.49ms` |
| Identity generator `--version` | PASS (`exit_code=0`) | Printed `v1.4.0`; `314` HLE calls, `wall=205.65ms` |
| Default PQ hybrid (`ML-KEM-768 + X25519`) generate + encrypt + decrypt | PASS (`exit_code=0`) | `65,536` B -> `67,195` B (`payload.age`, SHA-256 `3648d91f81e76dba8dbc1ecb2842225c3d4c279f003a9ed4d8faa93328cd2079`) -> `65,536` B byte-exact SHA-256 match |
| Classic `X25519` (`-pq=false`) generate + encrypt + decrypt | PASS (`exit_code=0`) | `65,536` B -> `65,736` B (`payload_x25519.age`, SHA-256 `cd53be6bfa9f979a642c6086ef2f286c17febb55f83170bdf21affa772ab90b7`) -> `65,536` B byte-exact SHA-256 match |

## Verification

- Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 clippy warnings)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings)
  - `cargo test -p al-hle --lib -q`: PASS (`1069 passed; 0 failed; 1 ignored` in `13.90s`, including 4 new `human_cpp_batch8` tests holding `lock_global_os_ext_for_test()`)
  - `cargo run -p xtask -- policy`: PASS (`1216` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
