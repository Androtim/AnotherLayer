# Entry #950: M12 Batch 58 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry950-m12-batch58`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **22 new documented Win64 OS/CRT/MSVC/GDI32/User32/WinMM/Crypt32 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch58.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`), reusing existing shared helpers `cli_batch8_ext::hle_crt_copysign` and `gui_apps_batch8::hle_copysignf`, plus **1 root-cause PE64 resource parser fix** in `crates/al-loader/src/resources.rs` allowing empty `IMAGE_RESOURCE_DIR_STRING_U` (`Length == 0`) entries accepted by the Windows loader.

It live-verifies **10 strictly permissive (`MIT` / `Apache-2.0` / `Zlib` / `BSD-3-Clause`)** official, unmodified Windows x64 open-source releases (11 archives/binaries total including bonus `ILSpy`, zero overlap with Batches 1-57 across all prior devlog entries, unpacked strictly inside `/tmp/al-m12-batch58/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `Orama-Interactive/Pixelorama` `v1.2.5` (`MIT`, C++ Godot 4.8 engine + GDScript pixel art editor, `104.4 MB`):
   - **Unlocked `Pixelorama.exe`** from `[parse error: pe64::resources] empty resource name string at 0x160` (root-cause fix in `crates/al-loader/src/resources.rs`) straight to live execution (`702/702`, `unresolved=0`, `198,798` relocs, `166,253` SEH entries, `4` TLS callbacks).
   - `--headless --version`: printed `4.8.stable.official.6b1d9928d` (`97,218` HLE calls, `dyn_load=4`, `dyn_proc=9`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,630.04ms`).
   - `--headless --help`: printed full Godot Engine v4.8 CLI reference (`7,897` stdout bytes, `98,841` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,830.70ms`).
   - `--headless --quit`: printed `Godot Engine v4.8.stable.official.6b1d9928d - https://godotengine.org` before timing out at `25s` during full scene initialization.
2. `SFML/SFML` `3.1.0` (`Zlib`, C++ MSVC 2022 multimedia/graphics/audio/network library and example suite):
   - **Unlocked 16 audited PE64 binaries straight to `100.0%` (`unresolved=0`)**:
     - `sfml-system-3.dll`: `131/132 -> 132/132`.
     - `window.exe` (`226/229 -> 229/229`), `win32.exe` (`299/302 -> 302/302`), `vulkan.exe` (`274/277 -> 277/277`), `voip.exe` (`214/215 -> 215/215`), `text.exe` (`292/295 -> 295/295`), `tennis.exe` (`351/354 -> 354/354`), `stencil.exe` (`234/237 -> 237/237`), `sound-effects.exe` (`355/358 -> 358/358`), `sockets.exe` (`193/195 -> 195/195`), `shader.exe` (`328/331 -> 331/331`), `sftp.exe` (`263/265 -> 265/265`), `raw_input.exe` (`290/293 -> 293/293`), `opengl.exe` (`326/329 -> 329/329`), `keyboard.exe` (`320/323 -> 323/323`), and `joystick.exe` (`293/296 -> 296/296`).
   - **Real OpenGL + FreeType rendering (`text.exe`, `--max-frames 3`, cwd=example dir):** rendered frames cleanly and exited **`exit_code=0` (`crt_exit`, `483,815` HLE calls, `dyn_load=2`, `dyn_proc=981`, `hle_errors=0`, `1,749.33ms`)**.
   - **Real multi-codec audio decode and playback (`sound.exe`, cwd=example dir):** decoded and played `killdeer.wav` (`5.12s`, `22050 Hz` mono), `doodle_pop.ogg` (`24.00s`, `44100 Hz` stereo), `ding.flac` (`1.99s`, `44100 Hz` mono), and `ding.mp3` (`1.99s`, `44100 Hz` mono), exiting **`exit_code=0` (`crt_exit`, `82,490` HLE calls, `dyn_load=20`, `dyn_proc=64`, `hle_errors=0`, `865.05ms`)**.
   - **Real audio capture/playback (`sound-capture.exe`):** enumerated `AnotherLayer Audio Output`, recorded and played back at `44100 Hz` mono, printed `Done!`, exited **`exit_code=0` (`crt_exit`, `13,855` HLE calls, `dyn_load=40`, `dyn_proc=128`, `hle_errors=0`, `159.01ms`)**.
   - `sound-device.exe`: enumerated `AnotherLayer Audio Output` cleanly and paused at interactive prompt (`(Y/N):`).
   - `sockets.exe`, `voip.exe`, `sftp.exe`: booted cleanly into interactive console prompts; `window.exe` reached WGL/OpenGL initialization via Mesa EGL/Zink.
3. `bblanchon/pdfium-binaries` `chromium/8244` (`MIT` packaging / `BSD-3-Clause` PDFium, C++ Clang/Chromium PDF engine `pdfium.dll`, `7.9 MB`):
   - **Unlocked `bin/pdfium.dll`** from `166/170` (`unresolved=4`: `GDI32.dll!GdiComment`, `GetObjectType`, `GetTextFaceA`, `StrokeAndFillPath`) to **`170/170` (`unresolved=0`)**.
4. `google/mtail` `v3.0.8` (`Apache-2.0`, Go `go1.21.1` log metrics extraction VM/compiler):
   - `--version`: printed `mtail version 3.0.8 git revision d4b8a7111c756f22f568f04c0d1ea3f3ec161494 go version go1.21.1 go arch amd64 go os windows` (`47/47`, `unresolved=0`, `52,463` relocs, `11,638` SEH entries, `678` HLE calls, `dyn_load=11`, `dyn_proc=33`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `138.92ms`).
   - `--help`: printed full flag reference (`733` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `125.52ms`).
   - Note: `-progs T:\sample.mtail -compile_only -dump_bytecode -logtostderr` opened `T:\sample.mtail` and stopped with `hashing failed for "sample.mtail": read T:\sample.mtail: The handle is invalid.` (recorded under Follow-Up Findings).
5. `prometheus/pushgateway` `v1.11.4` (`Apache-2.0`, Go `go1.27.1` Prometheus metrics push acceptor):
   - `--version`: printed `pushgateway, version 1.11.4 (branch: HEAD, revision: 3e29338978f3046ba1a602d6cca520121ab91112)`, `go version: go1.27.1`, `platform: windows/amd64` (`50/50`, `unresolved=0`, `62,868` relocs, `13,063` SEH entries, `1,045` HLE calls, `dyn_load=8`, `dyn_proc=20`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `140.69ms`).
   - `--help`: printed full CLI usage (`2,944` stdout bytes, `998` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `161.44ms`).
6. `prometheus/statsd_exporter` `v0.31.0` (`Apache-2.0`, Go `go1.26.7` StatsD-to-Prometheus exporter):
   - `--version`: printed `statsd_exporter, version 0.31.0 (branch: HEAD, revision: 715f2b6565c491d017c1bf3b431e02d5515ffbf0)`, `go version: go1.26.7`, `platform: windows/amd64` (`50/50`, `unresolved=0`, `59,104` relocs, `12,400` SEH entries, `727` HLE calls, `dyn_load=8`, `dyn_proc=22`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `128.60ms`).
   - `--help`: printed full CLI usage (`4,573` stdout bytes, `809` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `148.22ms`).
7. `supabase/cli` `v3.8.0` (`MIT`, TypeScript / Bun standalone Zig+C+++JavaScriptCore Windows x64 binary, `122.0 MB`):
   - `--version`: printed `3.8.0` (`406/406`, `unresolved=0`, `71,306` relocs, `51,911` SEH entries, `4` TLS callbacks, **`1,037,327` HLE calls**, `dyn_load=9`, `dyn_proc=17`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `4,364.13ms`).
   - `--help`: printed full CLI documentation (`exit_code=0`, `hle_errors=0`).
8. `microsoft/garnet` `v2.2.15` (`MIT`, C#/.NET 10 ReadyToRun cache store + C/C++/Rust native DLLs):
   - Static audit resolved `100.0%` (`unresolved=0`) across all 5 native/host PE64 binaries: `GarnetServer.exe` (`125/125`), `lua54.dll` (`99/99`), `bftree_garnet.dll` (`77/77`), `diskann_garnet.dll` (`69/69`), and `native_device.dll` (`173/173`).
   - `GarnetServer.exe --help`: booted apphost (`161` HLE calls, `hle_errors=0`, `exit_code=0x80008083`, `28.81ms`) and reported missing framework-dependent `.NET 10.0.15` runtime.
9. `PowerShell/PowerShell` `v7.7.1` (`MIT`, C#/.NET self-contained `pwsh.exe` + `hostfxr.dll` + `coreclr.dll`):
   - `pwsh.exe` (`99/99`, `unresolved=0`) and `hostfxr.dll` (`102/102`, `unresolved=0`).
   - **Advanced `coreclr.dll`** from `337/368` (`31` unresolved) to **`346/368` (`22` unresolved)** by resolving all 9 missing `ucrtbase.dll` / `kernel32.dll` CoreCLR imports (`_ltow_s`, `iswascii`, `CopyContext`, `GetNumaProcessorNodeEx`, `GetSystemDefaultLCID`, `GetThreadIdealProcessorEx`, `SetThreadIdealProcessorEx`, `RtlInstallFunctionTableCallback`, `WerRegisterRuntimeExceptionModule`; remaining `22` are `ntdll` growable function table APIs, `ole32`, and `oleaut32` ordinals).
   - `pwsh.exe --version`: ran `24,097` HLE calls (`hle_errors=0`, `105.57ms`) before failing at `coreclr.dll` load (`HRESULT: 0x8007007F`).
10. `microsoft/sbom-tool` `v4.1.5` (`MIT`, C#/.NET single-file self-contained `sbom-tool-win-x64.exe`, `81.0 MB`):
    - **Advanced `sbom-tool-win-x64.exe`** from `428/463` (`35` unresolved) to **`441/463` (`22` unresolved)** by resolving all 13 missing `ucrtbase.dll` / `kernel32.dll` CoreCLR imports (remaining `22` are strictly `ole32` marshaling/spy APIs and `oleaut32` ordinals).
11. `icsharpcode/ILSpy` `v11.3` (`MIT`, C#/.NET decompiler, bonus archive):
    - `ILSpy.exe` resolved **`125/125` (`unresolved=0`)** and ran apphost (`224` HLE calls, `hle_errors=0`, `exit_code=0x80008083`, `34.52ms`), reporting missing framework-dependent `.NET 10.0.16` runtime.

## Root-Cause Loader Fix (`crates/al-loader/src/resources.rs`)

- Updated `read_dir_string_u16` to return `Ok(String::new())` when `IMAGE_RESOURCE_DIR_STRING_U.Length == 0` instead of rejecting with `empty resource name string`. Real-world Windows PE64 images such as Godot icon-patched executables (`Pixelorama.exe`, `RT_GROUP_ICON`) emit zero-length resource names that the Windows loader accepts. Added unit test `empty_resource_name_string_is_accepted` (`al-loader`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch58.rs`)

Implemented **22 unique documented exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`user32.dll` (1 export):** `ChangeDisplaySettingsW` (headless sandbox contract returning `DISP_CHANGE_SUCCESSFUL` without altering host monitor modes).
- **`winmm.dll` (1 export):** `joyGetDevCapsW` (matches `joyGetNumDevs() == 0` returning `MMSYSERR_NODRIVER` with parameter/ID validation).
- **`crypt32.dll` (1 export):** `CertEnumCRLsInStore` (returns `NULL` with `CRYPT_E_NOT_FOUND` for empty sandbox cert stores).
- **`msvcp140.dll` (2 exports):**
  - `?narrow@?$ctype@_W@std@@QEBAD_WD@Z` (ASCII narrowing with default fallback).
  - `?resetiosflags@std@@YA?AU?$_Smanip@H@1@H@Z` (MSVC x64 hidden `sret` returning `StdSmanipInt` clearing `mask` at `ios_base::_Fmtflags` offset `0x18`).
- **`gdi32.dll` (4 exports):** `GdiComment`, `GetObjectType`, `GetTextFaceA` (reports `"Segoe UI"` with length-query support), `StrokeAndFillPath`.
- **`ucrtbase.dll` / `msvcrt.dll` (6 exports):** `_itow_s`, `_ltow_s` (delegates to `_itow_s` for Win64 LLP64 32-bit `long`), `_copysign` (reuses `cli_batch8_ext::hle_crt_copysign`), `_copysignf` (reuses `gui_apps_batch8::hle_copysignf`), `_isnanf`, `iswascii`.
- **`kernel32.dll` / `kernelbase.dll` (7 exports):** `CopyContext` (copies `1232`-byte x64 `CONTEXT` preserving `ContextFlags` at `0x30`), `GetNumaProcessorNodeEx`, `GetSystemDefaultLCID` (`0x0409`), `GetThreadIdealProcessorEx`, `SetThreadIdealProcessorEx`, `RtlInstallFunctionTableCallback`, `WerRegisterRuntimeExceptionModule`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`.NET` CoreCLR remaining `22` exports (`pwsh/coreclr.dll` and `sbom-tool-win-x64.exe`):** All `ucrtbase.dll` and `kernel32.dll` CoreCLR imports are now resolved. Remaining items are `ntdll.dll!RtlDeleteGrowableFunctionTable`, `ntdll.dll!RtlGrowFunctionTable`, 9 `ole32.dll` marshaling/spy APIs (`CoGetContextToken`, `CoGetMarshalSizeMax`, `CoGetObjectContext`, `CoMarshalInterface`, `CoRegisterInitializeSpy`, `CoReleaseMarshalData`, `CoRevokeInitializeSpy`, `CoUnmarshalInterface`, `CoWaitForMultipleHandles`), and 13 `OLEAUT32.dll` ordinal mappings (`#17`, `#18`, `#20`, `#37`, `#41`, `#44`, `#77`, `#147`, `#162`, `#164`, `#183`, `#228`, `#323`).
2. **`mtail.exe` `ReadFile` handle error during `-progs T:\sample.mtail -compile_only`:** `mtail.exe` opened `T:\sample.mtail` via `CreateFileW` and then reported `read T:\sample.mtail: The handle is invalid.` Investigating Go `os.Open` / `internal/poll` handle tracking in `al-runtime`'s `linux64_exec.rs` will unblock full `.mtail` bytecode compilation.
3. **`supabase.exe --completions bash`:** Timed out after `20s` with no output while `--version` and `--help` exited `0` cleanly.
4. **`Pixelorama.exe --headless --quit`:** Printed the Godot 4.8 banner and timed out at `25s` during full scene initialization.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al-m12-batch58/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `mtail.tar.gz` | 9,125,537 | `6c44b8e3c8bfd9f22b1c20c908c2f3b5089afb68814ffb5fc7c8d06d61b548aa` | Apache-2.0 |
| `pushgateway.tar.gz` | 12,546,950 | `65760946d07b8df3e256f3e2b6e15295a90ad8dad95f2966d118a1ac7046d33e` | Apache-2.0 |
| `statsd_exporter.tar.gz` | 9,617,137 | `2a6d4bbee96336bb9ef15a538ba31a0b522bf07a2a5c10a7b90feac484e9bd5f` | Apache-2.0 |
| `pixelorama.zip` | 41,470,077 | `23b7a783ebd51e3ff939ccebb6713dec2c649943493bb7650202e138d25285a6` | MIT |
| `garnet.zip` | 29,514,222 | `4edb21afc42d036b2e7feca27e982377988097428e32d0cdf300c07ca822d42a` | MIT |
| `supabase.tar.gz` | 54,241,213 | `cdddbc58030d2d87cc1efca3d8c3080588d465efeaa7ea282aed70a4631e2b61` | MIT |
| `sbom-tool-win-x64.exe` | 81,033,848 | `625767b371b7fdd58f40f618b8a86da0247a33c89e419039c86b4edba1dad4b5` | MIT |
| `pwsh.zip` | 115,465,936 | `8f4c3878c8da9a5a599c23294fd585ab3c4269a4ec140cf18b7904cdca132a48` | MIT |
| `sfml.zip` | 71,671,863 | `2d32d05591ae218eeae67da32c84435877db52d6e276d60cc2cc9c8adb5f4152` | Zlib |
| `pdfium.tgz` | 4,169,121 | `10b05c6add7e0cdc5d675321b794215356c3ec48bff410c673d62a83538b798b` | MIT / BSD-3-Clause |
| `ilspy.zip` | 20,473,195 | `dc61dea1bc2569416500ef4c2d005d583b41b95388c093446a9dddb2f2eeacd3` | MIT |

### Extracted Key PE64 Binaries

- `mtail/mtail.exe` (`17,368,064` B): `3b65ebdc06175ae8864e1419f26c094e79e7cd8eaa0b5c75e885c05f461a015d`
- `pushgateway/pushgateway-1.11.4.windows-amd64/pushgateway.exe` (`22,484,480` B): `cb4599ac5249ab43d9371b0628bf72bfcd6e17e643cf8e5c5ce7fe9c3f5748cf`
- `statsd_exporter/statsd_exporter-0.31.0.windows-amd64/statsd_exporter.exe` (`18,814,464` B): `b0550f15190b745d0917e4e35b15d37f64027d2ce585a51c745b2d6c961d050b`
- `pixelorama/Pixelorama-Windows-64bit/Pixelorama.exe` (`104,419,328` B): `8885793a920ff4f8bccd021278dc5d94fc42adfd63db6569664446e64682cb1c`
- `garnet/net10.0/GarnetServer.exe` (`40,103,512` B): `65347233b2b3abe0711595e7ca936468c22b6abc648dac19cfd23e75c53cfa5a`
- `garnet/net10.0/lua54.dll` (`523,264` B): `2d563db79f53acca0164fa0c0d53f99e2d1bd0d50b427b85c7cc2b2158657833`
- `garnet/net10.0/bftree_garnet.dll` (`393,568` B): `904da9e6bd73a1920bd55886f95d602a389b1c240833e829294e7778375bdee4`
- `garnet/net10.0/diskann_garnet.dll` (`1,700,864` B): `9e06ee48dac65b7ac3c569eef59f91a19fed662055817980a79ea9fa36e6e6a0`
- `garnet/net10.0/native_device.dll` (`388,408` B): `fd8884cc4a6a1b8a0aa8efd19f8702ea839702fcb05713a409b7c3389a535c79`
- `supabase/supabase.exe` (`121,995,776` B): `cf20a6e8c502944451ad089d6a890a09061da134eb08bf349a03f517646a28d9`
- `pwsh/pwsh.exe` (`212,784` B): `1d95a10b09d3d2de2afbd95b2094a7de1c4c7196381b73c4a47cb3338109861d`
- `pwsh/coreclr.dll` (`4,946,728` B): `f0420c9cac0f66e069539df07783beea3a64a08d15fe064a1754832265601308`
- `pwsh/hostfxr.dll` (`369,488` B): `0ffea6028870990e6e4448c8c56f93044ffd51467b8df137f0ba6c5bd0905510`
- `sfml/SFML-3.1.0/bin/sfml-system-3.dll` (`2,890,240` B): `92c20728d8bf28d3213d416a5f3200bb8bd9ba27e0131de13936417b21ff3401`
- `sfml/SFML-3.1.0/examples/sound_capture/sound-capture.exe` (`1,343,488` B): `85d135e2ccab57326276d962bf8945c7b0c325deef20aeab1b68058438be0182`
- `sfml/SFML-3.1.0/examples/sound_device/sound-device.exe` (`1,241,600` B): `02703e45ae0377edeafc6d861d2d581b243abe334686e4bca9a9bc30e89d2a6a`
- `sfml/SFML-3.1.0/examples/sound/sound.exe` (`1,248,768` B): `4d7ab1c365e15810aff81dc3c9345966f3a38b997d2958fdba3af014ccefbb56`
- `sfml/SFML-3.1.0/examples/voip/voip.exe` (`3,855,360` B): `8138171084a8bd53620ab530260445f64a305b8c6d5e7403b35b1e7e4e85a63a`
- `sfml/SFML-3.1.0/examples/sockets/sockets.exe` (`3,558,912` B): `d739754aa2dcaaa2a5c3f4a4282a3ae13ffa3ff730beb9e10adc28c7eb8f1d68`
- `sfml/SFML-3.1.0/examples/sftp/sftp.exe` (`3,747,840` B): `f5abf7015cd32b2b3a25c865784f665fa5ac71e6504a95a6f144bdbc922e8254`
- `pdfium/bin/pdfium.dll` (`7,876,608` B): `f8cea576810eeec19bb58c26a9119759c50d9e418d6be39057e6b1437ef7f760`
- `ilspy/ILSpy.exe` (`234,104` B): `1ddaa0e3d64cab6a0020abdeaa7d3a846a62b1e2fe384c65fb2d664b5ff7829a`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 21s`).
  - `cargo test -p al-hle --lib -j 3`: passed (`1391 passed; 0 failed; 1 ignored; 11.69s`).
  - `cargo test -p al-loader --lib -j 3`: passed (`73 passed; 0 failed; 0 ignored; 0.46s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`50.28s`).
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2340` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al-m12-batch58` removed inside WSL and verified absent (`CLEANUP_OK: True`).
