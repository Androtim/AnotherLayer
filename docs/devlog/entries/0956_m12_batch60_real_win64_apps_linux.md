# Entry #956: M12 Batch 60 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry956-m12-batch60`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **15 new documented Win64 OS/COM/SetupAPI/WinMM exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch60.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`), including a sandboxed in-memory RIFF/WAVE `mmio*` layer with packed Win64 `MMIOINFO` (`100` bytes), `MMCKINFO` (`20` bytes), and `MMTIME` (`12` bytes) layouts and even-byte RIFF chunk padding.

It live-verifies **10 strictly permissive (`MIT` / `BSD-2-Clause` / `BSD-3-Clause` / `Apache-2.0`)** official, unmodified Windows x64 open-source releases (19 audited PE64 binaries, zero overlap with Batches 1-59 across all prior devlog entries, unpacked strictly inside `/tmp/al-m12-batch60/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `OpenMPT/openmpt` (`libopenmpt` `0.8.9`, `openmpt123.exe`, `BSD-3-Clause`, C++ MSVC 19.44 tracker audio engine and CLI renderer, `2.8 MB`):
   - **Unlocked `openmpt123.exe`** from `15` unique unresolved OS imports across `ole32.dll`, `SETUPAPI.dll`, and `WINMM.dll` to **`0` unresolved OS imports** (`188/188` OS imports resolved: `WINMM.dll` `36/36`, `KERNEL32.dll` `135/135`, `SETUPAPI.dll` `7/7`, `ADVAPI32.dll` `2/2`, `ole32.dll` `8/8`; the remaining `17` imports belong to its sibling `openmpt-mpg123.dll`, which itself audits at `78/78`, `100.0%`).
   - `--version`: printed `openmpt123 v0.8.9, libopenmpt 0.8.9+r25651` (`551` HLE calls, `dyn_load=14`, `dyn_proc=24`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `88.76ms`).
   - `--short-version`: printed `0.8.9 / 0.8.9+r25651 / 1.32.11.02-r25651 ...` (`545` HLE calls, `exit_code=0`, `ExitProcess`, `97.64ms`).
   - `--long-version`: printed compiler `Microsoft Compiler 19.44.35228`, features `+ZLIB +MPG123 +VORBIS +PLUGINS`, PortAudio V19.7.0-devel, and FLAC 1.5.0 (`767` HLE calls, `exit_code=0`, `ExitProcess`, `95.25ms`).
   - `--help` / `--license` / `--credits`: printed full CLI reference (`5,213` stdout bytes, `830` HLE calls, `exit_code=0`, `90.98ms`), license (`2,411` stdout bytes, `619` HLE calls, `exit_code=0`, `94.70ms`), and contributor credits (`exit_code=0`).
   - `--probe sample.mod`: verified a 4-channel ProTracker `M.K.` module (`2,140` B), printed `Probe......: Success` (`585` HLE calls, `dyn_load=15`, `dyn_proc=25`, `exit_code=0`, `82.15ms`).
   - `--info sample.mod`: parsed ProTracker MOD metadata (`Title: AnotherLayer Test`, `Duration: 00:07.680`, `Channels: 4`, `Orders: 1`, `Patterns: 1`, `Samples: 31`; `1,208` HLE calls, `exit_code=0`, `97.32ms`).
   - `--quiet --render --output-type wav sample.mod`: executed **`375` live `WINMM.dll` `mmio*` HLE calls** (`2,658` total HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `112.36ms`) through our sandboxed in-memory RIFF/WAVE writer (zero host path escape).
   - `--quiet --render --output-type raw sample.mod`: synthesized and wrote **`2,987,520` bytes** of real raw PCM audio output (`3,439` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `104.56ms`).
2. `google/agi` `v3.3.3` (`Apache-2.0`, Google Android GPU Inspector: C++ graphics replay VM, protobuf device probe, Go graphics API server, and Go trace CLI):
   - `gapir.exe --version`: printed `GAPIR version 3.3.3.5f97b4fd99a9459320b782203ce2de5351a1e661` (`269/269`, `unresolved=0`, `19,440` relocs, `19,628` SEH entries, `3` TLS callbacks, `1,001` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `167.74ms`).
   - `gapir.exe --help`: printed full replay VM CLI flags (`1,779` stdout bytes, `1,057` HLE calls, `exit_code=0`, `crt_exit`, `171.84ms`).
   - `device-info.exe` (no args): emitted **`1,859` bytes of real JSON protobuf** hardware/OS/ABI introspection including CPU model, `GenuineIntel`, `X86_64`, `cores: 24`, and `LittleEndian` ABI layout (`195/195`, `unresolved=0`, `6,418` relocs, `9,595` SEH entries, `3` TLS callbacks, `11,767` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `125.41ms`).
   - `gapis.exe --help`: printed full graphics API server CLI reference (`1,456` stdout bytes, `294/294`, `unresolved=0`, **`418,244` relocs**, `22,067` SEH entries, `3` TLS callbacks, `3,137` HLE calls, `dyn_load=10`, `dyn_proc=43`, `hle_errors=0`, `exit_code=2`, `ExitProcess`, `649.84ms`).
   - `gapit.exe help`: printed full trace debugger verb list (`3,513` stdout bytes, `265/265`, `unresolved=0`, `99,488` relocs, `16,045` SEH entries, `3` TLS callbacks, `2,963` HLE calls, `dyn_load=9`, `dyn_proc=39`, `hle_errors=0`, `exit_code=2`, `ExitProcess`, `10,341.37ms`).
   - `agi.exe --help`: GUI launcher timed out at `15s` (recorded under Follow-Up Findings).
3. `KhronosGroup/OpenCL-SDK` `v2026.12.21` (`Apache-2.0`, C/C++ MSVC OpenCL SDK utilities):
   - `clinfo.exe --version`: printed `clinfo version 3.1.26.09.26` (`81` imports: `65` OS imports resolved, `16` sibling `OpenCL.dll` imports; `1,720` relocs, `211` SEH entries, `5` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `30.98ms`).
   - `cllayerinfo.exe --help`: printed `No OpenCL layers are loaded.` (`90/90`, `unresolved=0`, `322` relocs, `268` SEH entries, `89` HLE calls, `dyn_load=3`, `dyn_proc=3`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `31.66ms`).
   - `OpenCL.dll`: audited at `68/68` (`100.0%`, `unsupported=0`).
4. `editorconfig/editorconfig-core-c` `v0.12.11` (`BSD-2-Clause`, C MSVC EditorConfig core library and CLI; distinct from Go `editorconfig-checker` tested in Batch 40):
   - `editorconfig.exe --version`: printed `EditorConfig C Core Version 0.12.11` (`89` imports: `78` OS imports resolved, `11` sibling `editorconfig.dll` imports; `886` relocs, `434` SEH entries, `114` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `35.88ms`).
   - `editorconfig.exe ec_sample/main.rs`: parsed a real `.editorconfig` file and emitted `indent_style=space`, `indent_size=4`, `end_of_line=lf`, `tab_width=4` (`236` HLE calls, `dyn_load=10`, `dyn_proc=11`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `37.65ms`).
   - `editorconfig.dll`: audited at `78/78` (`100.0%`, `unsupported=0`).
5. `mandiant/GoReSym` `v3.4.1` (`MIT`, Go PE/ELF/Mach-O symbol recovery tool by Google Mandiant FLARE):
   - `-about`: printed version and MIT attribution (`1,049` stdout bytes, `48/48`, `unresolved=0`, `21,036` relocs, `3,051` SEH entries, `289` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `83.65ms`).
   - `-p GoReSym.exe`: recovered **`206,493` bytes of real JSON** metadata (Go `1.26.8`, BuildId, `TabMeta`, `ModuleMeta`, and file paths) from its own PE64 binary (`19,079` HLE calls, `dyn_load=5`, `dyn_proc=14`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `214.02ms`).
6. `itchio/butler` `v15.32.0` (`MIT`, Go binary patcher, archive inspector, and uploader CLI; bundled `c7zip.dll` `89/89` and `7z.dll` `89/89` both audit `100.0%`):
   - `version`: printed `v15.32.0, built on Oct  6 2026 @ 04:11:49, ref 336f95416289de8fd17589000d48de5526c1a8f2` (`191/191`, `unresolved=0`, `108,226` relocs, `23,264` SEH entries, `3` TLS callbacks, `784` HLE calls, `dyn_load=9`, `dyn_proc=28`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `254.88ms`).
   - `ls editorconfig-core-c/bin`: listed directory contents with exact sizes (`editorconfig.dll` `422.50 KiB`, `editorconfig.exe` `152.00 KiB`, `pcre2-config` `2.18 KiB`; `1,257` HLE calls, `dyn_load=9`, `dyn_proc=33`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `379.46ms`).
   - `file editorconfig.exe`: identified `PE32+ executable (console) x86-64, for MS Windows` (`2,380` HLE calls, `exit_code=0` on initial run; timed out once at `20s` in the sweep, noted below).
7. `claudiodangelis/qrcp` `v0.12.0` (`MIT`, Go QR-code local file transfer server):
   - `version`: printed `qrcp 0.12.0 [date: 2026-11-21T19:09:17Z]` (`46/46`, `unresolved=0`, `51,360` relocs, `10,938` SEH entries, `489` HLE calls, `dyn_load=10`, `dyn_proc=29`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `141.49ms`).
   - `--help`: printed full CLI usage (`2,150` stdout bytes, `523` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `138.03ms`).
8. `bep/s3deploy` `v2.16.0` (`MIT`, Go static site deployer):
   - `-V`: printed `s3deploy v2.16.0, commit e5e75954b7c9585ef4729fd67b39be0e18fb298c, built at 2026-04-09T10:21:39Z` (`48/48`, `unresolved=0`, `8,688` SEH entries, `493` HLE calls, `dyn_load=6`, `dyn_proc=15`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `133.54ms`).
   - `-h`: printed version and usage header (`503` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `129.41ms`).
9. `jedisct1/piknik` `0.10.2` (`BSD-2-Clause`, Go encrypted cross-machine clipboard tool):
   - `-version`: printed `Piknik v0.10.2 (protocol version: 6)` (`46/46`, `unresolved=0`, `13,522` relocs, `2,806` SEH entries, `221` HLE calls, `dyn_load=6`, `dyn_proc=15`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `58.81ms`).
   - `-h`: printed clean exit (`249` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`).
10. `AcademySoftwareFoundation/OpenCue` (`openrqd.exe`, `v1.37.0`, `Apache-2.0`, ASWF VFX render-farm host daemon):
    - `--version`: loaded config cleanly, attempted localhost report connection, and exited cleanly (`214/214`, `unresolved=0`, `25,220` relocs, `27,674` SEH entries, `2,876` HLE calls, `dyn_proc=4`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `208.88ms`).

## New Win64 Exports

Implemented **15 unique new exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch60.rs` (pure Rust `std`, zero external crates, zero host escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ole32.dll` / `combase.dll` (2):** `CoGetInterfaceAndReleaseStream`, `CoMarshalInterThreadInterfaceInStream`.
- **`setupapi.dll` (2):** `SetupDiGetDeviceInterfaceAlias`, `SetupDiOpenDeviceInterfaceRegKey`.
- **`winmm.dll` (11):** `mmioOpenW`, `mmioClose`, `mmioWrite`, `mmioGetInfo`, `mmioSetInfo`, `mmioAdvance`, `mmioCreateChunk`, `mmioAscend`, `waveInGetErrorTextW`, `waveInMessage`, `waveOutGetPosition`.
  - Struct layouts match Win64 `<pshpack1.h>` definitions with compile-time size checks: `MmioInfo` (`100` bytes, `adwInfo[3]`), `MmioChunkInfo` (`20` bytes), `MmTime` (`12` bytes).
  - Sandboxed in-memory RIFF/WAVE engine handles `MMIO_ALLOCBUF` allocation and cleanup, `RIFF`/`LIST`/subchunk headers, chunk size backpatching, and odd-length even-byte RIFF padding inside `mmioAscend`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`openmpt123.exe --render --output-type wav`:** Exercised `375` live `WINMM.dll` `mmio*` calls and exited `0` cleanly, while raw PCM rendering wrote `2,987,520` bytes directly to disk. Backing `mmioOpenW` with the attached sandboxed `VfsRouter` (instead of strictly ephemeral in-memory buffers) is a clean follow-up to persist rendered `.wav` files safely inside the VFS.
2. **`agi.exe --help` and `gapis.exe -version`:** Both timed out at `15s` (`agi.exe` is a Java/Swing wrapper launcher; `gapis.exe -version` printed the version string before blocking on shutdown/listener).
3. **`butler.exe help` and intermittent `butler.exe file` timeout:** `butler.exe help` printed full usage text before timing out at `15s`; `butler.exe file editorconfig.exe` succeeded in `2,380` HLE calls on the first run and hit a `20s` timeout on a later sweep run, worth investigating Go runtime timer/futex teardown under load.
4. **`openmpt123.exe --list-devices`:** Exited `1` after printing CLI usage because `openmpt123` uses `--device ?` for device help rather than `--list-devices`.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al-m12-batch60/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `GoReSym.zip` | 3,524,565 | `c051f182412197d834bd3cbd91424831b7aadb85dfe6548603873672560a8dea` | MIT |
| `OpenCL-SDK.zip` | 1,186,255 | `841b4cbdeb0933a41563cdf52dc36147b89abb713c11f5ba6248d7b03f891537` | Apache-2.0 |
| `agi.zip` | 137,220,305 | `3fad329ede78ee3d8fb9947906b138afa851c851ad22b20fb47d5388e25500c2` | Apache-2.0 |
| `butler.zip` | 10,682,772 | `3b5b0ecbdc881fb5394a9094bce13dfcfc602e9c586224b44adc9f859eaf1222` | MIT |
| `editorconfig-core-c.zip` | 1,431,602 | `dc3a7b1eee449bc9d0b9cc08bf61bc7434b1a7f9fe4f593f9bf979d5d38f5e0a` | BSD-2-Clause |
| `libopenmpt.zip` | 14,831,700 | `d20c7589b323013ce55d2198fd55f1a0586e66b98c7cede59dea7ee97460eb79` | BSD-3-Clause |
| `openrqd.exe` | 10,228,736 | `f92fcb8241662ccc8886baef5ab2db39e75e90f4110e519193908dbc8417a66b` | Apache-2.0 |
| `piknik.zip` | 2,621,793 | `4f9c7e0aa12971d988c00bf2e6a8926c9691c467d2fd21f264446aa8822208b0` | BSD-2-Clause |
| `qrcp.zip` | 4,854,766 | `bfdbc7aa1c3136e37186afa335b7c1f8c21a92f8a329dab12815b352811b240c` | MIT |
| `s3deploy.zip` | 4,317,951 | `77408e02dde65ff41f5813da78e82d0154d015f6491dd55d8e27f42bae923dd0` | MIT |

### Extracted Key PE64 Binaries

- `libopenmpt/openmpt123/amd64/openmpt123.exe` (`2,788,864` B): `9d809056e40e3d004b1ab9275081ee8ddb9d1874999369189d0ba172e7c3131c`
- `libopenmpt/openmpt123/amd64/openmpt-mpg123.dll` (`462,336` B): `877627a0e0e5988592e1a1d46ff0fc827a4936ffe8e25333dfbfa79234cea83f`
- `agi/agi/gapir.exe` (`8,028,960` B): `cbe969c6233ba8a8d8c340379151195bc77b0cf758c1e73c42e77c842457018f`
- `agi/agi/gapis.exe` (`132,921,856` B): `ceaa33d2026d9fc583205279b7c6016caf060d90d3d7ceac2870545e18dc0705`
- `agi/agi/gapit.exe` (`26,169,448` B): `23e574971160d9efae9d82ea920ac268e70984f655fc57422405f97ba6d7edca`
- `agi/agi/device-info.exe` (`3,422,608` B): `833b58c64e588f3dc1aa19179920d8c039093acd8450f3e68e58811e00414ea6`
- `OpenCL-SDK/OpenCL-SDK-v2026.12.21-Win-x64/bin/clinfo.exe` (`143,872` B): `3c68ea5826053948e766afd250b3168b7a3102ae8eb031d645b1e936b3edee0e`
- `OpenCL-SDK/OpenCL-SDK-v2026.12.21-Win-x64/bin/cllayerinfo.exe` (`74,240` B): `d032a420616bdaee83439067005b9a89fafe89489d744575f2c688ff7465cdd9`
- `OpenCL-SDK/OpenCL-SDK-v2026.12.21-Win-x64/bin/OpenCL.dll` (`85,504` B): `06d8ccb1457374b7c1b437162fc2c97efad4e1afff87dbdb0f0ed6b60b251d69`
- `editorconfig-core-c/bin/editorconfig.exe` (`155,648` B): `997c85e76b175126a880399edf22f049472c4db6414d9220bfc47ca8a20a79f1`
- `editorconfig-core-c/bin/editorconfig.dll` (`432,640` B): `562c0addf0aa7488a2372cccb6bc1bcc558ef0c14ea0813ee6f421d4d37f2571`
- `GoReSym/GoReSym.exe` (`5,547,520` B): `9d9f4f2cd828d062d68d75af525a3a628fcfdb322ac05f48fe6b450dbade45f7`
- `butler/windows-amd64/butler.exe` (`24,721,176` B): `c3358decbf3ac585833ce12b464c084d7049d51928fb57087a22a6fd2911bc98`
- `butler/windows-amd64/c7zip.dll` (`593,696` B): `73b7235bfa41907b8770e1fe0f8b4cb35d5b5a89a7cb72f0c5658a53fd5575ad`
- `butler/windows-amd64/7z.dll` (`1,922,328` B): `285725fd4998b59d4591121c2b9e0ff4d15bc584e20712b215317142b9c6f937`
- `qrcp/qrcp.exe` (`12,157,952` B): `ac53c6df45062614b1baee18bf23d44cdc27a6c19582d17d2f6436e72082b401`
- `s3deploy/s3deploy.exe` (`11,510,272` B): `e5aed14fae1967ecfc73d0face09140448c028458d0d6d201f839b483d45018c`
- `piknik/win64/piknik.exe` (`4,530,176` B): `dc0ea1b402df6589aa95122eae3bf55e923da4d8401d2154fb96b4b1c0dea5b1`
- `openrqd/openrqd.exe` (`10,228,736` B): `f92fcb8241662ccc8886baef5ab2db39e75e90f4110e519193908dbc8417a66b`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `35.21s`).
  - `cargo test -p al-hle --lib -j 3`: passed (`1397 passed; 0 failed; 1 ignored; 11.39s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`1m 11s`).
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2368` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al-m12-batch60` removed inside WSL and verified absent (`CLEANUP_OK: True`).
  - `Cargo.lock` unchanged (`0` external crates).
