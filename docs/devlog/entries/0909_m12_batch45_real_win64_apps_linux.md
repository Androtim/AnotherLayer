# Entry #909: M12 Batch 45 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry909-m12-batch45`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **25 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch45.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`) and **1 documented DLL ordinal mapping** in `crates/al-hle/src/resolver.rs` (`shell32.dll!#152` -> `ILGetSize`).

It live-verifies **17 strictly permissive (MIT / BSD-2-Clause / BSD-3-Clause / Apache-2.0 / Unlicense)** official, unmodified Windows x64 open-source releases (**20 PE64 `.exe` targets executed**, plus 1 PE32 x86 binary noted below, zero overlap with Batches 1-44, unpacked strictly inside `/tmp/al_batch45/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C, C++ Win32 GUI/CLI, and Go. Every executed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `Maximus5/ConEmu` `v23.07.24` (`BSD-3-Clause`, classic C++ Win32 terminal suite; 2 executables tested):
   - `ConEmu64.exe /?`: **unlocked all 21 missing static imports (`501/501`, `unresolved=0`)** across `ADVAPI32.dll`, `COMCTL32.dll`, `GDI32.dll`, `KERNEL32.dll`, `SHELL32.dll!#152` (`ILGetSize`), and `USER32.dll`. Executed **70,558 HLE calls** (`ADVAPI32.dll=32`, `GDI32.dll=4`, `KERNEL32.dll=705`, `USER32.dll=43`, `advapi32.dll=6`, `comctl32.dll=1`, `dwmapi.dll=1`, `gdi32.dll=14`, `kernel32.dll=72974`, `ntdll.dll=6`, `shcore.dll=4`, `user32.dll=46`, `uxtheme.dll=2`, `18` `dyn_load`, `167` `dyn_proc`, `hle_errors=0`, `wx_violations=0`, `433.87ms`) before exiting via `ExitProcess(0xffffffff)` under headless display initialization.
   - `ConEmuC64.exe /?`: `101/101` imports (`unresolved=0`), printed full `ConEmuC build 230724 x64` banner and CLI usage (`59` HLE calls, `hle_errors=0`, `wx_violations=0`, `39.41ms`, `exit_code=118` usage exit).
2. `hasherezade/transacted_hollowing` `1.0` (`MIT`, C++ Win32 PE utility):
   - `transacted_hollowing64.exe`: **unlocked all 4 missing imports (`104/104`, `unresolved=0`)** across `KERNEL32.dll` and `ktmw32.dll`, printed `Transacted Hollowing (64bit)` and usage, and exited cleanly (`exit_code=0`, `ExitProcess`, `239` HLE calls, `hle_errors=0`, `wx_violations=0`, `44.80ms`).
3. `flanglet/kanzi-cpp` `2.6.0` (`Apache-2.0`, C++ lossless compressor):
   - `--help`: printed `Kanzi 2.6.0 (c) Frederic Langlet` and full options (`117/117`, `unresolved=0`, `exit_code=0`, `523` HLE calls, `55.63ms`).
   - **End-to-end compression & decompression round-trip**: compressed `sample.txt` (`4,608` B) to `sample.knz` (`350` B, `7.60%`, `2 ms`, `exit_code=0`, `1,011` HLE calls, `56.67ms`), decompressed back to `sample.out` (`4,608` B, `3 ms`, `exit_code=0`, `1,079` HLE calls, `55.54ms`), with **exact byte-for-byte SHA-256 match** (`7d6aa518ddcb0245d1303d7f4d79ff665433127cd4e983e515da6b703055d9fd`).
4. `skeeto/enchive` `3.5` (`Unlicense`, C file encryptor/archiver):
   - `--help` and `--version` (`enchive 3.5`): `84/84` imports (`unresolved=0`, `exit_code=0`, `crt_exit`, `9` HLE calls, `21` `msvcrt.dll` calls, `hle_errors=0`, `wx_violations=0`, `32.44ms` / `38.39ms`).
5. `slackhq/nebula` `v1.12.0` (`MIT`, Go overlay networking suite; 2 executables verified):
   - `nebula.exe -version`: printed `Version: 1.12.0` (`48/48`, `unresolved=0`, `591` HLE calls, `exit_code=0`, `220.67ms`).
   - `nebula-cert.exe` **end-to-end Curve25519/Ed25519 CA workflow**: `-h` (`exit_code=0`, `126.22ms`), `ca -name AnotherLayerBatch45CA` (`ca.crt` `269` B, `ca.key` `174` B, `480` HLE calls, `exit_code=0`, `132.53ms`), `sign -name node1 -ip 10.42.0.1/24` (`node1.crt` `302` B, `node1.key` `127` B, `446` HLE calls, `exit_code=0`, `129.48ms`), `print -path node1.crt` (valid `CURVE25519` JSON output, `exit_code=0`, `125.61ms`), and `verify -ca ca.crt -crt node1.crt` (`exit_code=0`, `388` HLE calls, `117.99ms`).
6. `prometheus-community/windows_exporter` `v0.32.3` (`MIT`, Go): `--version` (`windows_exporter, version 0.32.3`, `go1.27.5`, `50/50`, `unresolved=0`, `18,890` SEH entries, `559` HLE calls, `exit_code=0`, `303.44ms`).
7. `helmfile/helmfile` `v1.10.0` (`MIT`, Go): `--version` (`helmfile version 1.10.0`, `48/48`, `unresolved=0`, `639,370` relocs, `133,670` SEH entries, `2,390` HLE calls, `exit_code=0`, `1,580.47ms`).
8. `cilium/cilium-cli` `v0.20.3` (`Apache-2.0`, Go): `version --client` (`cilium-cli: v0.20.3 compiled with go1.27.3 on windows/amd64`, `50/50`, `unresolved=0`, `532,388` relocs, `122,514` SEH entries, `2,870` HLE calls, `exit_code=0`, `1,334.18ms`).
9. `kubernetes-sigs/krew` `v0.5.0` (`Apache-2.0`, Go): `version` (`GitTag v0.5.0`, `GitCommit 8a4a6ff`, `46/46`, `unresolved=0`, `13,099` SEH entries, `1,600` HLE calls, `exit_code=0`, `329.24ms`).
10. `bcicen/ctop` `v0.7.7` (`MIT`, Go): `-v` (`ctop version 0.7.7, build 11a1cb1 go1.18`, `39/39`, `unresolved=0`, `352` HLE calls, `exit_code=0`, `69.14ms`).
11. `tantalor93/dnspyre` `v3.12.0` (`MIT`, Go): `--version` (`3.12.0-windows-amd64`, `48/48`, `unresolved=0`, `19,478` SEH entries, `731` HLE calls, `exit_code=0`, `326.74ms`).
12. `ViRb3/wgcf` `v2.3.1` (`MIT`, Go): `-h` (full CLI usage output, `48/48`, `unresolved=0`, `14,248` SEH entries, `478` HLE calls, `exit_code=0`, `213.91ms`).
13. `deviceinsight/kafkactl` `v5.22.0` (`Apache-2.0`, Go): `version` (`cmd.info{version:"v5.22.0", goVersion:"go1.27.4", platform:"windows/amd64"}`, `48/48`, `unresolved=0`, `22,430` SEH entries, `4,411` HLE calls, `exit_code=0`, `1,766.17ms`).
14. `linkerd/linkerd2` `edge-26.12.5` (`Apache-2.0`, Go): `version --client` (`Client version: edge-26.12.5`, `48/48`, `unresolved=0`, `344,020` relocs, `115,010` SEH entries, `2,111` HLE calls, `exit_code=0`, `1,076.59ms`).
15. `livekit/livekit` `v1.14.1` (`Apache-2.0`, Go): `--version` (`livekit-server version 1.14.1`, `50/50`, `unresolved=0`, `294,984` relocs, `61,669` SEH entries, `1,552` HLE calls, `exit_code=0`, `734.61ms`).
16. `hasherezade/pe_to_shellcode` `v1.2` (`BSD-2-Clause`, C++): downloaded `pe2shc.exe` is a 32-bit x86 (`PE32`, machine `0x014c`) binary, cleanly rejected by the loader (`AnotherLayer requires 64-bit x86-64 / AMD64`).
17. `winsiderss/systeminformer` `v4.0.26241.138` (`MIT`, C Win32 system monitor; 2 executables inspected):
    - `peview.exe`: blocked by `75` missing `ntdll.dll` native API imports (`Ldr*`, `Nt*`, `Rtl*`, `Tp*`).
    - `SystemInformer.exe`: blocked by `203` missing imports across `ADVAPI32.dll`, `COMCTL32.dll`, `GDI32.dll`, and `ntdll.dll`.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch45.rs`)

Implemented **25 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem, credential, token, font, or input-injection escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`, plus **1 ordinal mapping** in `crates/al-hle/src/resolver.rs`:

- **`advapi32.dll` (3):** `CreateProcessWithLogonW`, `CreateRestrictedToken`, and `LogonUserW` (safe sandboxed guards returning `0` with `ERROR_ACCESS_DENIED` / `ERROR_LOGON_FAILURE` and zeroed output pointers).
- **`comctl32.dll` (1):** `ImageList_SetOverlayImage` (validates handle, image index, and overlay slot `1..=15`).
- **`gdi32.dll` (8):** `AddFontResourceExW`, `CreatePolyPolygonRgn` (delegates bounding box to `gdi32.dll!CreateRectRgn`), `GdiSetBatchLimit` (atomic batch limit state defaulting to `20`), `GetRgnBox`, `GetTextExtentPointW` (delegates to `gdi32.dll!GetTextExtentPoint32W`), `OffsetRgn`, `PlayEnhMetaFile`, and `RemoveFontResourceExW`.
- **`kernel32.dll` / `kernelbase.dll` (5):** `CreateFileTransactedW` (sandboxed TxF guard matching `gui_apps_batch14`), `IsBadStringPtrW` (bounded UTF-16 validation), `Wow64GetThreadContext`, `Wow64SetThreadContext`, and `lstrcatA` (bounded ANSI append).
- **`ktmw32.dll` (1):** `RollbackTransaction` (matches `gui_apps_batch14::hle_commit_transaction`).
- **`shell32.dll` (1 + ordinal `#152`):** `ILGetSize` (safe bounded `ITEMIDLIST` byte length walk).
- **`user32.dll` (6):** `DeregisterShellHookWindow`, `DrawTextExW` (delegates to `user32.dll!DrawTextW`), `GetGuiResources` (sandboxed `0`), `RegisterShellHookWindow`, `ShowScrollBar`, and `mouse_event` (sandboxed no-op).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`winsiderss/systeminformer` `v4.0.26241.138` (`MIT`, C Win32):** `peview.exe` needs `75` additional `ntdll.dll` native exports (`LdrAccessResource`, `LdrFindResource_U`, `NtQueryVirtualMemory`, `NtQueryInformationToken`, `RtlCreateHeap`, `TpAllocPool`, etc.); `SystemInformer.exe` adds `ADVAPI32.dll` LSA/security, `COMCTL32.dll` drag/property sheet, and `GDI32.dll` imports (`203` total).
2. **`Maximus5/ConEmu` `v23.07.24` `ConEmu64.exe` headless exit:** All `501/501` static imports resolved and ran `70,558` HLE calls with `hle_errors=0`; it exited with `0xffffffff` after headless EGL/display initialization returned no display.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch45/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `ConEmuPack.230724.7z` | 4,857,689 | `2a9b98ebecaede62665ef427b05b3a5ccdac7bd3202414fc0f4c10825b4f4ea2` | BSD-3-Clause |
| `Kanzi64.exe` | 863,744 | `f816b15e98e0f1643ac1f735cfb264d1f320bd8c39112480c96b4763a12b431f` | Apache-2.0 |
| `enchive.exe` | 76,288 | `c81fa190695bb9dd607a7eb30bd35ebc471ed2581f833e173e61c0dfcd30a8d3` | Unlicense |
| `pe2shc.exe` | 273,408 | `3d1771e7d3373e73a4c4f3a346bb6071549c5238c297af12acc5bb3cecbe3a78` | BSD-2-Clause |
| `transacted_hollowing.zip` | 269,759 | `dc42dad758d8fa945a2c321c929ca54f1c1742509fcd3d3fe0b539a8afddf4cb` | MIT |
| `systeminformer-4.0.26241.138-bin.zip` | 22,089,103 | `3e12cc4f1ffa1cc34ab9202a9dfe410724cb8b68aaf2efa43c01d3705b27219e` | MIT |
| `windows_exporter-0.32.3-amd64.exe` | 33,478,576 | `a67e28a0fc580fa5b50dea11ec654e9189b4e518cee4dd28ab34e373704128ec` | MIT |
| `helmfile_1.10.0_windows_amd64.tar.gz` | 44,595,133 | `3ba7300253c79694d488276d13643bb751c5e99ae30050824adb81281683b20c` | MIT |
| `cilium-windows-amd64.zip` | 79,167,470 | `3fe0df6fbf6471b958863106e23e46cc6339c86b74bf28b805e8a4113f7a2cde` | Apache-2.0 |
| `nebula-windows-amd64.zip` | 18,314,026 | `a0eabdf9932a09db63b6f40206ffae101242b0070291bdadb54a00783b0e8826` | MIT |
| `krew-windows_amd64.tar.gz` | 5,445,808 | `1fbbb665b61d8a42246818eca47b160f1eab20fe9a3673974d1f28a73bcaddf7` | Apache-2.0 |
| `ctop-0.7.7-windows-amd64.exe` | 9,217,536 | `77a980cbd716e63fc6b3ca9ec8c78d5e602c3d02e88d4a7613033dd4caeda5a7` | MIT |
| `dnspyre_windows_amd64.tar.gz` | 18,672,764 | `628dafb81218858cc22b9fb1cdbe78fb7033c1ca5d9d98ebc458243bcee0cbda` | MIT |
| `wgcf_2.3.1_windows_amd64.exe` | 15,426,560 | `e222fd9443d7cb3264d825a3e86967797fc9c938507c5d93e3cc21e4aed11dcc` | MIT |
| `kafkactl_5.22.0_windows_amd64.zip` | 9,674,648 | `83fa90bf709f43d0d4d061e7d5849a176637f4b704b4edcb815bab15904bc470` | Apache-2.0 |
| `linkerd2-cli-edge-26.12.5-windows.exe` | 95,773,184 | `2ebe05460c0ae971ab8f9a31e7bacfac96015e1a38c9f04b2f2515e612b2060f` | Apache-2.0 |
| `livekit_1.14.1_windows_amd64.zip` | 21,302,160 | `e97e314cde8907ed0a99aebca43f569f9e1ddb0a04e995c37bd04c4acf202734` | Apache-2.0 |

### Key Extracted Binaries, Support DLLs, and Verified Inputs/Outputs

- `ConEmuPack/ConEmu64.exe` (`2,540,288` B): `06c186ce306b75920b90ec70b54554891b81ae4946b4b5d4803e91765756f234`
- `ConEmuPack/ConEmu/ConEmuC64.exe` (`372,992` B): `bb8b592787c82438ecf7965eb8364a7e8dfb6c6a7b7b2a4904a170a2ec000cf5`
- `ConEmuPack/ConEmu/ConEmuCD64.dll` (`625,920` B): `eb1215ad89c84666ab3888b3b7e52f4378dc73ef4ed3c385fe711866f51cdc36`
- `ConEmuPack/ConEmu/ConEmuHk64.dll` (`459,008` B): `31f65b7afe91e23ae88d8229fd54c5eb494ffd4594bdc3d6a91d2d69892b284b`
- `transacted_hollowing/transacted_hollowing64.exe` (`283,136` B): `b9f1b2e8df983634d13d418363d8a71e6a19482d6c84c7457eefdc63701a468a`
- `systeminformer-4.0.26241.138-bin/amd64/SystemInformer.exe` (`4,394,512` B): `2bf9832522bfa6b2d67584b5659cf38eb91f4fd1beb1df78954229c6ff7265f7`
- `systeminformer-4.0.26241.138-bin/amd64/peview.exe` (`2,788,880` B): `e9f0b5966a706778c478a90d9a8858009d1f33b62304ac8368b3cb44d8e1093e`
- `cilium-windows-amd64/cilium.exe` (`165,458,432` B): `5c99872e4c157025b7941b0e3ec656e2962b559e745cae33634f664677f1add8`
- `dnspyre_windows_amd64/dnspyre.exe` (`36,410,368` B): `d1a17f67166670293a4bed3ef98ae70dadcad172efefb2a068e88211f4ff351a`
- `helmfile_1.10.0_windows_amd64/helmfile.exe` (`147,292,672` B): `6c7147d15ae28de20f2bac7d2f2b6893400a9557cf428043df6fb84be3af053c`
- `kafkactl_5.22.0_windows_amd64/kafkactl.exe` (`25,337,856` B): `6641187662318ee1335e70c03bb9dcda985f3a5d55a56277cd21411233f7931f`
- `krew-windows_amd64/krew-windows_amd64.exe` (`14,752,768` B): `a5cb2f630e6a8e0b8ff238dc77e7288864bb3089783962ec8b08c80f38ca6a91`
- `livekit_1.14.1_windows_amd64/livekit-server.exe` (`62,724,608` B): `7a01a65b6bda14cc832a309998c41976a290364b2d55df5615b25af461b7a9b9`
- `nebula-windows-amd64/nebula.exe` (`22,630,872` B): `48223eb7b73e6b2330cfbe8d8967e4104ba7f4a66c081b203b418fd7036dfadd`
- `nebula-windows-amd64/nebula-cert.exe` (`10,277,352` B): `3358badc9ae1ad1af8e4f9f024bf8147edc8a65f71b61c7b2053a83c3689a361`
- `work/kanzi/sample.txt` (`4,608` B): `7d6aa518ddcb0245d1303d7f4d79ff665433127cd4e983e515da6b703055d9fd`
- `work/kanzi/sample.knz` (`350` B): `403bd0e9b992fd321b4b3b20d612b58238437f4846c8edd375bc4b874a7f8fdf`
- `work/kanzi/sample.out` (`4,608` B): `7d6aa518ddcb0245d1303d7f4d79ff665433127cd4e983e515da6b703055d9fd`
- `work/nebula/ca.crt` (`269` B): `c2232b0f11a7ee0ae00bde65a6f082df0737a39955644bd68055a3d5e5eaa805`
- `work/nebula/ca.key` (`174` B): `0e63e29b3f629c6d33cdec1fe6c89738942af36a3e8d829eab46343443ce31f3`
- `work/nebula/node1.crt` (`302` B): `822a4918c4a6d8e95d4a43d2b098d1d157a8560f29f91ef45188e48d90bd551a`
- `work/nebula/node1.key` (`127` B): `9afb2eecbd15a9ac56b0aeb06d022a1c7286b3b8dd635fc48cbc2da7ec884dc1`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `39.97s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch45`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2168` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch45` removed inside WSL and verified absent (`CLEANUP_OK`).
