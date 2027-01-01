# Entry #958: M12 Batch 61 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry958-m12-batch61`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **19 new documented Win64 OS/CRT/MSVC/SetupAPI/NetApi32/TDH/GLU32 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch61.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`) and fixes a **real `SIGABRT` integer overflow panic** in `crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs` (`nt_timeout_to_ms` negating `i64::MIN`, which Windows NT and Zig's `std.Thread.Futex` pass to `NtWaitForSingleObject` as an infinite relative wait).

It live-verifies **8 strictly permissive (`MIT` / `BSD-2-Clause` / `BSD-3-Clause` / `Apache-2.0`)** official, unmodified Windows x64 open-source releases (20 audited PE64 binaries across C++ MSVC, C MinGW, Zig, Go, and Qt5; zero overlap with Batches 1-60 across all prior devlog entries, unpacked strictly inside `/tmp/al-m12-batch61/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `DCMTK/dcmtk` `DCMTK-3.7.1` (`BSD-3-Clause` OFFIS e.V. copyright, C++ MSVC medical DICOM imaging toolkit with 67 CLI tools and 31 DLLs):
   - **Unlocked `ofstd.dll`** (`NETAPI32.dll` `1/1`, `MSVCP140.dll` `112/112`, `unresolved=0` OS imports; remaining `6` belong to sibling `oficonv.dll`) and enabled `dcmdump.exe`, `dcm2json.exe`, and `dcm2xml.exe` to execute live.
   - `dcmdump.exe --version`: printed `$dcmtk: dcmdump v3.7.1 2026-10-15 $`, `ZLIB 1.3.2`, and `Citrus iconv FreeBSD 13.1` (`1,187` HLE calls, `dyn_load=4`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `78.22ms`).
   - `dcmdump.exe sample.dcm`: parsed a real Part-10 DICOM file (`354` B, Explicit VR Little Endian) (`30,642` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `168.85ms`).
   - `dcm2json.exe sample.dcm`: emitted complete, valid DICOM JSON containing every tag (`"00080060": "CT"`, `"00081030": "AnotherLayer Batch 61 Test"`, `"00100010": {"Alphabetic": "DOE^JANE"}`, `"00100020": "AL-958"`, `"00180015": "PHANTOM"`; `30,551` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `164.46ms`).
   - `dcm2xml.exe sample.dcm`: emitted XML header and parsed dataset elements (`31,838` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `174.88ms`).
2. `apitrace/apitrace` `15.0.1` (`MIT`, C++ MSVC graphics API tracer and replayer toolkit):
   - **Unlocked `inject.exe`** from `125/134` (`9` unresolved `SETUPAPI.dll` imports) to **`134/134` (`unresolved=0`)**.
   - `apitrace.exe version`: printed `apitrace 15.0.1` (`102/102`, `unresolved=0`, `166` HLE calls, `dyn_load=7`, `dyn_proc=13`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `54.61ms`).
   - `apitrace.exe help`: printed full command reference (`166` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `55.54ms`).
   - `d3dretrace.exe --help`: printed full replay CLI options (`155/155`, `unresolved=0`, `15,978` relocs, `10,015` SEH entries, `328` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `60.94ms`).
   - `glretrace.exe --help`: printed full OpenGL replay CLI options (`160/160`, `unresolved=0`, `14,394` relocs, `14,310` SEH entries, `341` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `81.22ms`).
   - `gltrim.exe --help`: printed full trim CLI reference (`88/88`, `unresolved=0`, `154` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `43.15ms`).
   - `inject.exe` (no args): printed exact usage message (`134/134`, `unresolved=0`, `57` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `33.22ms`).
   - `preloader.exe`: audited at `23/23` (`unresolved=0`).
3. `dmtrKovalenko/odiff` `v4.5.1` (`MIT`, Zig SIMD pixel-by-pixel image comparison tool):
   - **Fixed real `SIGABRT` panic** in `cli_batch7_ext::nt_timeout_to_ms` (`attempt to negate with overflow` on `i64::MIN` passed to `NtWaitForSingleObject` by Zig's futex runtime).
   - `--version`: printed `odiff 4.5.1 - SIMD first pixel-by-pixel image comparison tool` (`144/144`, `unresolved=0`, `54` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `95.72ms`).
   - `a.png a.png`: printed `Images are identical` (`125` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `80.51ms`).
   - `a.png b.png diff.png`: printed `Found 16 different pixels (6.25%)` (exact match for a 4x4 red patch inside 16x16 PNGs) and wrote a valid **`349`-byte PNG** (`\x89PNG\r\n\x1a\n`; `141` HLE calls, `hle_errors=0`, `exit_code=22` as documented by `odiff`, `crt_exit`, `78.41ms`).
4. `nullclaw/nullclaw` `v2026.5.29` (`MIT`, Zig automation CLI, `6.5 MB`):
   - `--version`: printed `nullclaw 2026.5.29` (`187/187`, `unresolved=0`, `6,646` relocs, `2,052` SEH entries, `2` TLS callbacks, `98` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `72.32ms`).
   - `--help`: printed full command and option reference (`102` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `74.34ms`).
   - `capabilities --json`: emitted complete valid JSON capabilities manifest (`134` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `64.88ms`).
5. `bluenviron/mediamtx` `v1.23.0` (`MIT`, Go RTSP/RTMP/HLS/WebRTC/SRT media server, `59.1 MB`):
   - `--version`: printed `v1.23.0` (`50/50`, `unresolved=0`, `192,778` relocs, `34,917` SEH entries, `692` HLE calls, `dyn_load=13`, `dyn_proc=28`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `525.18ms`).
   - `--help`: printed full CLI usage (`697` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `431.55ms`).
   - `--validate-conf=mediamtx.yml`: validated a real YAML config file and printed `configuration file is valid` (`692` HLE calls, `dyn_load=13`, `dyn_proc=31`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `388.04ms`).
6. `containerd/nerdctl` `v2.4.5` (`Apache-2.0`, Go containerd CLI, `30.9 MB`):
   - `--version`: printed `nerdctl version 2.4.5` (`48/48`, `unresolved=0`, `137,454` relocs, `28,169` SEH entries, `1,369` HLE calls, `dyn_load=11`, `dyn_proc=34`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `344.52ms`).
   - `--help`: printed full CLI flag and command reference (`1,390` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `325.91ms`).
7. `ValdikSS/GoodbyeDPI` `0.2.2` (`Apache-2.0`, C MinGW network packet utility):
   - **Unlocked `goodbyedpi.exe`** from `1` unresolved OS import (`KERNEL32.dll!SetSearchPathMode`) to **`0` unresolved OS imports** (`95/101`; remaining `6` are sibling `WinDivert.dll` driver wrapper imports, which itself audits at `22/22`, `100.0%`).
   - `-h`: printed full `GoodbyeDPI v0.2.2` banner and usage options (`23` HLE calls, `dyn_load=1`, `hle_errors=0`, `exit_code=1` for unknown `-h`, `crt_exit`, `35.51ms`).
8. `google/orbit` `v1.0.2` (`BSD-2-Clause`, C++ MSVC + Qt5 profiler):
   - **Unlocked `Orbit64.dll`** from `231/232` to **`232/232` (`unresolved=0`)** via `MSVCP140.dll!?_Winerror_message@std@@YAKKPEADK@Z`.
   - **Unlocked `Qt5Core.dll`** from `296/298` to **`298/298` (`unresolved=0`)** via `VCRUNTIME140.dll!__telemetry_main_invoke_trigger` and `__telemetry_main_return_trigger`.
   - **Completed `orbit.exe` OS DLL coverage** on `tdh.dll` (`3/5` -> **`5/5`**) and `GLU32.dll` (`0/2` -> **`2/2`**); overall `orbit.exe` coverage moved from `564/1,932` to `569/1,932` (remaining imports are sibling Qt5/GLEW/libcurl DLLs).

## New Win64 Exports and Bug Fix

Implemented **19 unique new exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch61.rs` (pure Rust `std`, zero external crates, zero host escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`kernel32.dll` / `kernelbase.dll` (1):** `SetSearchPathMode` (validates `BASE_SEARCH_PATH_*` flags, rejects conflicting enable/disable or permanent-disable combinations, stores mode atomically, and enforces `BASE_SEARCH_PATH_PERMANENT` with `ERROR_ACCESS_DENIED`).
- **`netapi32.dll` (1):** `NetWkstaUserGetInfo` (levels `0` and `1` backed by `userenv_net_ext`'s tracked `NetApiBufferAllocate` so `NetApiBufferFree` frees cleanly).
- **`msvcp140.dll` (2):** `?get@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@AEA_W@Z` (MSVC x64 `vbptr` + `basic_ios` + `basic_streambuf` reader with `eofbit | failbit` on empty stream), `?_Winerror_message@std@@YAKKPEADK@Z`.
- **`vcruntime140.dll` / `vcruntime140_1.dll` (2):** `__telemetry_main_invoke_trigger`, `__telemetry_main_return_trigger`.
- **`glu32.dll` (2):** `gluErrorString`, `gluOrtho2D`.
- **`tdh.dll` (2):** `TdhGetEventMapInformation`, `TdhFormatProperty`.
- **`setupapi.dll` (9):** `CM_Get_Device_ID_ExA`, `SetupDiCallClassInstaller`, `SetupDiClassGuidsFromNameExA`, `SetupDiCreateDeviceInfoListExA`, `SetupDiGetClassDevsExA`, `SetupDiGetDeviceInfoListDetailA`, `SetupDiGetDeviceInstallParamsA`, `SetupDiOpenDeviceInfoA`, `SetupDiSetClassInstallParamsA`.

### Root-Cause Bug Fix (`cli_batch7_ext.rs`)

- **`nt_timeout_to_ms` `i64::MIN` negation overflow:** `NtWaitForSingleObject` panicked with `attempt to negate with overflow` when Zig's futex runtime passed `LARGE_INTEGER::QuadPart == i64::MIN` (the documented Windows NT sentinel for an infinite relative wait). Updated `nt_timeout_to_ms` to return `None` for `i64::MIN` (so `NtWaitForSingleObject` treats it as `INFINITE`) and use `val.unsigned_abs() / 10_000` for all other negative relative intervals, backed by unit test `nt_timeout_to_ms_handles_i64_min_without_overflow`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`dcmdump.exe sample.dcm` and `dcm2xml.exe sample.dcm` stdout formatting:** While `dcm2json.exe sample.dcm` emitted complete, valid JSON containing every DICOM tag verbatim, `dcmdump.exe` and `dcm2xml.exe` had blanked/missing field text after `# Used TransferSyntax: Little Endian Explicit` / `<element tag="0002,0000" vr="UL" vm="4`. Investigating `std::ostream` / `printf` formatting inside `ofstd.dll` or `ucrtbase` under `al-hle` is a worthwhile follow-up.
2. **`orbit.exe` and `qapitrace.exe` Qt5/Qt6 GUI stacks:** Both require large sibling Qt/GLEW/libcurl DLL exports beyond this batch's CLI scope (`Orbit64.dll` and `Qt5Core.dll` are already at `100%`).

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al-m12-batch61/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `dcmtk.zip` | 18,623,949 | `c2373fafdb8ab4e367ce06dd30214cafb1f27bec3f28a347a43456307ccae169` | BSD-3-Clause |
| `apitrace.7z` | 39,116,480 | `13f2787751249216e1750ef0af1acfaa7536fb653f1fd07f2745dc5a202cb3b8` | MIT |
| `mediamtx.zip` | 29,579,880 | `4bd2a2d5347c9644faa1479aacfb6bd7d376870f4b27a60de829ac8d3c5a1534` | MIT |
| `nerdctl.tar.gz` | 11,458,348 | `3707555855f5c7608f300ed4e34f24e3e3da923e4d6650424dbfa81c3a940cc4` | Apache-2.0 |
| `odiff.exe` | 3,501,568 | `f7ed9936ebe23f7b5571f927065f4e98d12bd8a1dfa7d12d6ca36f391d3b2aef` | MIT |
| `nullclaw.zip` | 2,581,140 | `1cf762c049ca9f2c8694d0ae3837d481c9e2c8a89b506744bacb68d2f6791db3` | MIT |
| `goodbyedpi.zip` | 635,551 | `00a2f8b99cd817f8c7fc4c449033015f039d18af213de78cb66bf202277c0628` | Apache-2.0 |
| `orbit.zip` | 10,717,357 | `a55df858a524b525db225be8028b491aad0737090ba9ce6cc3cbf0fff97645fb` | BSD-2-Clause |

### Extracted Key PE64 Binaries

- `dcmtk/dcmtk-20261015-108acda-win64/bin/dcmdump.exe` (`58,368` B): `1b9512589d29200b92736e8436f5cfc57a9616349ffd2159501f4264bcf367c1`
- `dcmtk/dcmtk-20261015-108acda-win64/bin/dcm2json.exe` (`65,024` B): `12f582daa115598623770b4229bf6bbe743d26a618f21ec9cc9a5eb2929b2979`
- `dcmtk/dcmtk-20261015-108acda-win64/bin/dcm2xml.exe` (`68,096` B): `3a7f7c58af494d160ac9da8f7a5599e6b3b979ceb274cf2e946a13491ebf17b5`
- `dcmtk/dcmtk-20261015-108acda-win64/bin/ofstd.dll` (`313,856` B): `ad8ca6dc95146ce99b8b23be57823d69bd93ef14898c68e7070d450ca4a9155b`
- `dcmtk/dcmtk-20261015-108acda-win64/bin/dcmdata.dll` (`2,339,328` B): `62825bebc7a45a83cb894393f9b1be679647db4e13067549f6361d5717f6f95b`
- `apitrace/apitrace-15.0.1-win64/bin/apitrace.exe` (`1,897,984` B): `3a2eb28ff4ad44e597d344e83a139899042b3e4db9150d384e0881ee7f28d00f`
- `apitrace/apitrace-15.0.1-win64/bin/d3dretrace.exe` (`2,432,000` B): `68e94fa918dd5f30db0fa226c1500800c020ca1786b1e8662a52a531b1b55fe5`
- `apitrace/apitrace-15.0.1-win64/bin/glretrace.exe` (`5,474,304` B): `946e53b684cbd4c7f0510970b407c31fdaf7788651144fc750528438202f9a0b`
- `apitrace/apitrace-15.0.1-win64/bin/gltrim.exe` (`919,552` B): `3e2836e6d7891beb213d431221e80d2b44a1564cd2ad2b2b05909e8f4688ea47`
- `apitrace/apitrace-15.0.1-win64/bin/inject.exe` (`176,640` B): `c3461e50d2904a51b3fbc124469bc131d0ac22aa1ef7b166d14d06f348db4344`
- `apitrace/apitrace-15.0.1-win64/bin/preloader.exe` (`15,360` B): `1c9a509ca70f9651fced4c891174e1c9561cc7a76f48c78b860ccdd45cae6d9b`
- `mediamtx/mediamtx.exe` (`59,134,976` B): `337b20b0c3c348dc96f7762734da7a71d1d37e4dfe4dcf291a88ffb467c193f7`
- `nerdctl/nerdctl.exe` (`30,859,264` B): `02ab6d9bac4bfca1856ce291d91c16953502c3183193d7674bb52a485048d5d5`
- `odiff.exe` (`3,501,568` B): `f7ed9936ebe23f7b5571f927065f4e98d12bd8a1dfa7d12d6ca36f391d3b2aef`
- `nullclaw/nullclaw.exe` (`6,531,584` B): `f94aa8ef0a0d0d317d08b3fdcc05bbe1c3d740dd7da2b824f748287aa522e8b5`
- `goodbyedpi/goodbyedpi-0.2.2/x86_64/goodbyedpi.exe` (`75,264` B): `331ac6c1d22ba5a0a217f3f27d0d823051869cafc8b8ef7f2002fa2accebc74e`
- `goodbyedpi/goodbyedpi-0.2.2/x86_64/WinDivert.dll` (`23,552` B): `a97859785a2df1d4462e7d48d33ccbd89fedd40dac4970f4afd89e63f59ee1ec`
- `orbit/ORBIT_PROFILER_1.0.2/orbit.exe` (`6,322,688` B): `04eb5fa3cb7a8053d129f9db03de52c29766094ff8810374ca8739859912b141`
- `orbit/ORBIT_PROFILER_1.0.2/Orbit64.dll` (`351,232` B): `4bb0ce08d5d441896af3b316a764cf92a335e11f33b0c42b9ad24becb74739e8`
- `orbit/ORBIT_PROFILER_1.0.2/Qt5Core.dll` (`5,663,744` B): `5790b1197d179e3050ebfa6e4a281f4445153e4c10918d99c8ec763bedd5d724`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 04s`).
  - `cargo test -p al-hle --lib -j 3`: passed (`1402 passed; 0 failed; 1 ignored; 11.62s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`42.05s`).
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2385` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (verified after creating this file).
- Cleanup:
  - `/tmp/al-m12-batch61` removed inside WSL and verified absent (`CLEANUP_OK: True`).
  - `Cargo.lock` unchanged (`0` external crates).
