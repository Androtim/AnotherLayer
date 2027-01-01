# Entry #915: M12 Batch 47 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry915-m12-batch47`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **19 missing or aliased documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch47.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`). Five of those entries cleanly reuse existing verified implementations (`wsock32.dll!AcceptEx` and `wsock32.dll!GetAcceptExSockaddrs` delegate to `gui_apps_batch12` under `mswsock.dll`, `kernel32.dll!IdnToAscii` and `kernel32.dll!IdnToUnicode` delegate to `cli_batch9_ext` under `normaliz.dll`, and `ucrtbase.dll!_wstat32` delegates to `crt_gdi_ext::hle_crt_wstat64`).

It live-verifies **12 strictly permissive (MIT / BSD-2-Clause / BSD-3-Clause / Apache-2.0)** official, unmodified Windows x64 open-source releases (**14 PE64 `.exe` targets tested**, zero overlap with Batches 1-46, unpacked strictly inside `/tmp/al_batch47/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C, C++ (MinGW and MSVC), SDL2, and Go utilities. Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `PurpleI2P/i2pd` `3.0.0` (`BSD-3-Clause`, C++ MinGW daemon with Boost 1.92.0 and OpenSSL 3.6.5):
   - `i2pd.exe --version`: **unlocked all 5 missing static imports (`410/415` -> `415/415`, `unresolved=0`)** across `ADVAPI32.dll`, `api-ms-win-crt-utility-l1-1-0.dll!lldiv`, and `WSOCK32.dll`. Printed `i2pd version 3.0.0 (0.9.71)`, `Boost version 1.92.0`, and `OpenSSL 3.6.5 29 Sep 2026` (`19,053` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `crt_exit`, `356.49ms`).
   - `i2pd.exe --help`: printed full CLI options listing (`23,721` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `crt_exit`, `380.94ms`).
2. `HaxeFoundation/hashlink` `1.16` (`MIT`, C VM, `hl.exe` + `libhl.dll`):
   - **unlocked `api-ms-win-crt-filesystem-l1-1-0.dll!_wstat32`** (`libhl.dll` moved from `177/178` to `178/178`, `unresolved=0`).
   - `hl.exe --version`: printed `1.16.0` (`7` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `crt_exit`, `50.74ms`).
   - `hl.exe --help`: printed `HL/JIT 1.16.0 (c)2015-2025 Haxe Foundation` and usage line (`7` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=1`, `crt_exit`, `53.12ms`).
3. `LongSoft/UEFITool` `v0.42.0` (`BSD-2-Clause`, C++ firmware builder):
   - `UEFIBuild.exe --version`: printed `UEFIBuild 0.42.0 (Dec 29 2026)` (`99/99`, `unresolved=0`, `1,444` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `152.90ms`).
   - `UEFIBuild.exe --help`: printed complete usage manual (`99/99`, `unresolved=0`, `1,441` HLE calls, `exit_code=0`, `ExitProcess`, `127.15ms`).
   - `UEFIBuild.exe` (no args) and `missing.bin --plan`: printed clean argument diagnostics (`exit_code=1`, `ExitProcess`, `1,459` / `1,467` HLE calls).
4. `clangen/musikcube` `3.0.5` (`BSD-3-Clause`, C++ terminal audio app; 2 executables tested):
   - `musikcube.exe`: **unlocked the single missing Win64 OS export (`api-ms-win-core-winrt-error-l1-1-1.dll!RoOriginateLanguageException`)** (`301/344` -> `302/344`; remaining `42` are side-by-side `libcrypto-3-x64.dll`, `libcurl.dll`, etc.). Both `musikcube.exe --help` and `musikcube-cmd.exe --help` now pass OS import resolution and hit a runtime `SIGSEGV` (`RC=139`, noted under Follow-Up Findings).
5. `skyjake/lagrange` `v2.0.7` (`BSD-2-Clause`, C/SDL2 browser; 2 executables tested):
   - `gmget.exe --help`: printed full Gemini CLI usage and options (`exit_code=0`, `crt_exit`, `297` HLE calls, `hle_errors=0`, `wx_violations=0`, `232.88ms`).
   - `lagrange.exe`: **unlocked both missing `KERNEL32.dll` imports (`CreateMailslotA`, `GetMailslotInfo`)**, dropping total unresolved imports from `71` across `5` DLLs to `69` across `4` DLLs. Remaining blocker is the circular side-by-side DLL load between `libfreetype-6.dll` and `libharfbuzz-0.dll` (noted under Follow-Up Findings).
6. `tstack/lnav` `v0.14.1` (`BSD-2-Clause`, C++ logfile navigator via `msys-2.0.dll`):
   - `msys-2.0.dll`: **reduced missing Linux HLE imports from `110` to `99`** by adding `CreateDirectoryExA`, `IsBadStringPtrA`, `IdnToAscii`, `IdnToUnicode`, and all 6 tape APIs. Remaining `99` exports are documented under Follow-Up Findings.
7. `goss-org/goss` `v0.4.10` (`Apache-2.0`, Go server validator):
   - `--version`: printed `goss version 0.4.10` (`46/46`, `unresolved=0`, `640` HLE calls, `exit_code=0`, `ExitProcess`, `202.54ms`).
   - `--help`: printed full command list (`exit_code=0`, `ExitProcess`).
   - `GOSS_USE_ALPHA=1 goss.exe -g goss_rel.yaml validate`: ran real YAML file validation (`exists: true`, `filetype: file`, `contains: ["batch47-demo"]`) against `bad_deploy.yaml` on disk and passed all checks (`Count: 3, Failed: 0, Skipped: 0`, `686` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `218.66ms`).
8. `kyverno/kyverno` `v1.20.0` (`Apache-2.0`, Go policy CLI):
   - `version`: printed `Version: v1.20.0`, `Time: 2026-11-11T12:42:56Z`, `Git commit ID: f666af06e9bd310c7e730f1523c0430e90371a89` (`50/50`, `unresolved=0`, `564,572` relocs, `144,629` SEH entries, `2,934` / `3,159` HLE calls, `exit_code=0`, `ExitProcess`, `1,429.18ms` / `1,515.19ms`).
   - `--help`: printed full subcommand reference (`3,324` HLE calls, `exit_code=0`, `ExitProcess`, `1,753.92ms`).
9. `smallstep/certificates` `v0.31.0` (`Apache-2.0`, Go PKI server):
   - `step-ca.exe version`: printed `Smallstep CA/0.31.0 (windows/amd64)` (`50/50`, `unresolved=0`, `239,186` relocs, `45,707` SEH entries, `1,721` HLE calls, `exit_code=0`, `ExitProcess`, `692.59ms`).
   - `step-ca.exe --help`: printed full CLI manual (`exit_code=0`, `ExitProcess`).
10. `go-gitea/gitea` `v29.0.0` (`MIT`, Go Git service):
    - `gitea.exe --version`: printed `gitea version 29.0.0 built with go1.27.5` (`50/50`, `unresolved=0`, `716,494` relocs, `98,162` SEH entries, `2,919` HLE calls, `exit_code=0`, `ExitProcess`, `1,329.17ms`).
    - `gitea.exe --help`: hit a Windows path-joining panic (`FilePathJoinAbs: "\\tmp\\al_batch47\\ext\\gitea\\tmp\\al_batch47\\ext\\gitea\\log"`), noted under Follow-Up Findings.
11. `zegl/kube-score` `v1.20.0` (`MIT`, Go Kubernetes analyzer):
    - `version`: printed `kube-score version: 1.20.0, commit: 81371e9f53b633bec69423fc298295bd71bd869a, built: 2025-04-28T16:54:40Z` (`46/46`, `unresolved=0`, `395` HLE calls, `exit_code=0`, `ExitProcess`, `208.91ms`).
    - `list`: printed complete Kubernetes check catalog (`464` HLE calls, `exit_code=0`, `ExitProcess`, `246.38ms`).
    - `score bad_deploy.yaml`: failed reading the YAML file with `The handle is invalid.` (`exit_code=1`, noted under Follow-Up Findings).
12. `GoogleContainerTools/container-structure-test` `v1.22.1` (`Apache-2.0`, Go container validator):
    - `version`: printed `1.22.1` (`47/47`, `unresolved=0`, `391` HLE calls, `exit_code=0`, `ExitProcess`, `161.86ms`).
    - `--help`: printed full command usage (`428` HLE calls, `exit_code=0`, `ExitProcess`, `195.96ms`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch47.rs`)

Implemented or aliased **19 documented Win64 exports** (pure Rust `std`, zero external crates, zero host service-control, mailslot IPC, tape device, or directory-template escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`advapi32.dll` (2):** `RegisterServiceCtrlHandlerA` and `StartServiceCtrlDispatcherA` (sandboxed returns with `ERROR_FAILED_SERVICE_CONTROLLER_CONNECT` or `ERROR_INVALID_PARAMETER`).
- **`combase.dll` (1, via `api-ms-win-core-winrt-error-l1-1-1.dll`):** `RoOriginateLanguageException` (returns `1` for non-zero HRESULTs and `0` for `S_OK`, no host WinRT restricted-error TLS object).
- **`kernel32.dll` / `kernelbase.dll` (12):** `CreateDirectoryExA`, `CreateMailslotA` (`ERROR_NOT_SUPPORTED`), `GetMailslotInfo` (writes `MAILSLOT_NO_MESSAGE` / zero counts and returns `0` with `ERROR_INVALID_HANDLE`), `IsBadStringPtrA` (safe bounded check), `IdnToAscii` and `IdnToUnicode` (delegated directly to `cli_batch9_ext` under `normaliz.dll`), plus the 6 documented tape APIs (`CreateTapePartition`, `EraseTape`, `GetTapeParameters`, `GetTapePosition`, `GetTapeStatus`, `PrepareTape`).
- **`ucrtbase.dll` / `msvcrt.dll` (2, via `api-ms-win-crt-filesystem-l1-1-0.dll` and `api-ms-win-crt-utility-l1-1-0.dll`):** `_wstat32` (delegates to `crt_gdi_ext::hle_crt_wstat64` and converts safely into the 36-byte `CrtStat32` struct, reusing `hle_crt_wstat64`'s `EINVAL` path for invalid pointers) and `lldiv` (implements the exact 16-byte hidden-`sret` Win64 x64 ABI convention with `out` in `rcx`, `numer` in `rdx`, `denom` in `r8`, returning `out` in `rax`, handling `denom == 0` and `i64::MIN / -1`).
- **`wsock32.dll` (2):** `AcceptEx` and `GetAcceptExSockaddrs` (delegated directly to `gui_apps_batch12` under `mswsock.dll`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`skyjake/lagrange` `v2.0.7` circular side-by-side DLL load:** `CreateMailslotA` and `GetMailslotInfo` are now resolved (`71` -> `69` unresolved); remaining loader failure is a circular import cycle between bundled `libfreetype-6.dll` and `libharfbuzz-0.dll`.
2. **`clangen/musikcube` `3.0.5` runtime `SIGSEGV`:** `RoOriginateLanguageException` is now resolved; both `musikcube.exe --help` and `musikcube-cmd.exe --help` fault with `RC=139` during runtime execution.
3. **`tstack/lnav` `v0.14.1` `msys-2.0.dll` imports:** Reduced from `110` to `99` missing Linux HLE imports (`EnumSystemLocalesEx`, `GetCurrentConsoleFontEx`, and remaining Cygwin/MSYS `KERNEL32.dll` / `ntdll.dll` native APIs).
4. **`go-gitea/gitea` `v29.0.0` `--help` path panic:** `--version` passes cleanly, while `--help` triggers `FilePathJoinAbs` with a doubled Linux path prefix (`\\tmp\\al_batch47\\ext\\gitea\\tmp\\al_batch47\\ext\\gitea\\log`).
5. **`zegl/kube-score` `v1.20.0` `score` file read error:** `version` and `list` pass cleanly, while `score bad_deploy.yaml` (both absolute and relative paths) reports `The handle is invalid.` when reading the file.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch47/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `lnav-0.14.1-windows-x86_64.zip` | 19,680,338 | `6eacbc1c540837cfef3bc555e985027d91638023462ecc96616c14ef49f521a1` | BSD-2-Clause |
| `UEFIBuild_0.42.0_win64.zip` | 2,384,200 | `e0df184de851e68b88565647f319db09ff79762a43f58c02f8e14b0d9ab5a2bc` | BSD-2-Clause |
| `musikcube_3.0.5_win64.zip` | 15,593,083 | `9c908eacc4b3d0bf494bc0a72048a9f3bb59ed6471c4571da8f5441e277fc883` | BSD-3-Clause |
| `i2pd_3.0.0_win64_mingw.zip` | 4,867,598 | `973abdd5793e05cd21171ee701f3e2603d756543872dfb81d0a5c2d1a3ff3fb3` | BSD-3-Clause |
| `lagrange_v2.0.7_windows-x64_portable.zip` | 15,524,459 | `61963ae5855f8b1c799ef2f2952c8f6bb31996d8838e8b9794eadd12bf62e26f` | BSD-2-Clause |
| `hashlink-1.16.0-win.zip` | 12,802,955 | `ec80b5bfbe93ae497ff43cd72d5bb4d906de3c6398839ba692fa28c47b54aa0f` | MIT |
| `gitea-29.0.0-windows-amd64.exe.xz` | 44,470,748 | `780d2384632dd5ab7d42aa3e8a3e3a4374edfc1a9c427056c91fa518615b4b00` | MIT |
| `step-ca_windows_0.31.0_amd64.zip` | 17,801,566 | `7a66a1cd9063a2418521b92b45d61f2eab805b5c984ceb9ced2ed7d3352f1d17` | Apache-2.0 |
| `kyverno-cli_v1.20.0_windows_x86_64.zip` | 48,360,663 | `8f90ecd540b87252eb6d43702bdf2543f7fd026043b4b28de4540338cf247725` | Apache-2.0 |
| `goss_0.4.10_windows_x86_64.zip` | 6,497,503 | `d4627639a75d52c26436add069553dbdae9fc4045dd832f26c70736f2f26f458` | Apache-2.0 |
| `kube-score_1.20.0_windows_amd64.tar.gz` | 5,411,436 | `21524bac56fc7309bd822af31d52e8c329874adba6135dc68db2a5c55db1a63e` | MIT |
| `container-structure-test-windows-amd64.exe` | 17,697,792 | `91d30f3cea928024663b04de9e66ef4d0fc17b2e5d00fdee268b1fe5daac1260` | Apache-2.0 |

### Key Extracted Binaries, Support DLLs, and Verified Test Inputs

- `UEFIBuild/UEFIBuild.exe` (`5,299,200` B): `01fd62b46008c0c38564eefe58abac2602dde03a45da227aa35d417fd7efe244`
- `gitea/gitea.exe` (`129,273,856` B): `45b3c9d039dc47b81ede1ac5678054d6715fe10db780ecd93e0eb34cffd87f3c`
- `goss/goss.exe` (`16,494,592` B): `f369db0c37ccb2dc8133d685199bd530abe13f562d0fa72601dbf0f0fc104816`
- `hashlink/hashlink-1.16.0-win/hl.exe` (`138,240` B): `4c1edfb4d21caedf0ef82a4ab2e26a3d003fff67818c9a127f784181ad7efc4a`
- `hashlink/hashlink-1.16.0-win/libhl.dll` (`480,256` B): `6e2b3fcbd4b309c562ce931d49613ec0717041e11710a5b034f8240355aa247b`
- `i2pd/i2pd.exe` (`12,551,680` B): `6f501e1f4625ad5f3f1075e2fd4f4096aaf664386b04c526cee9b05a7301c2a2`
- `kube-score/kube-score.exe` (`15,768,064` B): `bc5407f30e80534e746c6188409d07a2336c99227daac453d091f25f74f969f0`
- `kyverno/kyverno.exe` (`252,111,360` B): `28a355fccd113740c5b4735152d962362228cf90d2311c84394670f2d080f452`
- `lagrange/gmget.exe` (`293,216` B): `5a63a0e11127d8765f9af24130578a9a181a39575118573c31cc27620b3a3dab`
- `lagrange/lagrange.exe` (`3,838,304` B): `154871e7b82e7c8e7a3987acb1b4ebc76db5d2901348b08194cd6bd535b439bf`
- `lnav/lnav-0.14.1/bin/lnav.exe` (`26,868,000` B): `379306f152371507921ddcc32ecd749cee4d148667017196740f3f50647f3521`
- `lnav/lnav-0.14.1/bin/msys-2.0.dll` (`19,917,272` B): `e9f844d583593342bf8be6968a7ecb2afca67e961eaf626571df9f13ada0b758`
- `musikcube/musikcube-cmd.exe` (`4,439,552` B): `f81924eb376f0d37e0476f983850afbfdb584698d67713f879ec461f9bdfef9d`
- `musikcube/musikcube.exe` (`4,475,392` B): `639888ff261ca92f0e5e8794f6a525cf4d2f5893c372eea3ad8a82096f01821f`
- `step/step-ca.exe` (`57,448,960` B): `7a1cf0aa59aba313c201e8e19fa6825bfb6bd88668143c3ad5e92085a544f89e`
- `work/bad_deploy.yaml` (`275` B): `26769cb3fe79e7f967259a98e438f0250b5bf23b5ed4d525e67b3c9f008bff3b`
- `work/goss_rel.yaml` (`98` B): `48b9a04dd108910a98762d14503a47171c7876deafd34253f8b5345f509bdd77`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 05s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch47`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2196` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch47` removed inside WSL and verified absent (`CLEANUP_OK`).
