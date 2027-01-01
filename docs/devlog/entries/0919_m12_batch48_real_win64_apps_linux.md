# Entry #919: M12 Batch 48 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry919-m12-batch48`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **24 new documented Win64 OS exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch48.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`). Three of those entries cleanly reuse existing verified implementations (`advapi32.dll!RegCreateKeyA` and `advapi32.dll!RegDeleteKeyExA` delegate to `default_os_ext().advapi32`, and `kernel32.dll!GetStringTypeA` widens ANSI input and delegates to `sdl3_raylib_wgpu`'s `GetStringTypeW`).

It live-verifies **7 strictly permissive (BSD / MIT / Apache-2.0 / Public Domain)** official, unmodified Windows x64 open-source releases (**33 PE64 `.exe` targets plus `libcrypto.dll` tested**, zero overlap with Batches 1-47, unpacked strictly inside `/tmp/al_batch48/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C (Win32), C++ (MSVC), Nim/C, and Go utilities. Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `PowerShell/Win32-OpenSSH` `10.4.0.0p1-Preview` (`BSD`/OpenSSH, C Win32 suite with side-by-side `libcrypto.dll`; 14 `.exe` targets + `libcrypto.dll`):
   - **Unlocked all 9 missing Win64 OS imports** across `ADVAPI32.dll` (`LsaManageSidNameMapping`, `RegDeleteKeyExA`, `StartServiceA`), `KERNEL32.dll` (`ScrollConsoleScreenBufferA`), `Secur32.dll` (`LsaConnectUntrusted`, `LsaDeregisterLogonProcess`, `LsaLogonUser`, `LsaLookupAuthenticationPackage`, `LsaRegisterLogonProcess`), and `USERENV.dll` (`LoadUserProfileW`, `UnloadUserProfile`). All 14 executables now pass OS import resolution with side-by-side `libcrypto.dll` (`129/129`, `unresolved=0`, `exit_code=0`, `50.29ms`).
   - `ssh.exe -V`: printed `OpenSSH_for_Windows_10.4p1 Win32-OpenSSH-GitHub, LibreSSL 4.3.3` (`1,858` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `113.42ms`).
   - `sshd.exe -V`: printed `OpenSSH_for_Windows_10.4p1 Win32-OpenSSH-GitHub, LibreSSL 4.3.3` (`186` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `58.37ms`).
   - `sshd-session.exe -V`: printed `OpenSSH_for_Windows_10.4p1 Win32-OpenSSH-GitHub, LibreSSL 4.3.3` (`176` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `65.89ms`).
   - `sshd-auth.exe -V`: printed `OpenSSH_for_Windows_10.4 Win32-OpenSSH-GitHub, LibreSSL 4.3.3` (`1,719` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `64.23ms`).
   - `scp.exe -O`: printed full `usage: scp ...` (`320` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `56.35ms`).
   - `sftp.exe -h`: printed full `usage: sftp ...` (`252` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `49.59ms`).
   - `sftp-server.exe -h`: printed full `usage: sftp-server ...` (`272` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `50.05ms`).
   - `ssh-pkcs11-helper.exe -h`: printed `usage: ssh-pkcs11-helper [-v]` (`1,789` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `59.65ms`).
   - `ssh-sk-helper.exe -h`: printed `usage: ssh-sk-helper [-v]` (`243` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `56.31ms`).
   - `ssh-shellhost.exe --help`: printed `ssh-shellhost does not support command line: ...` (`106/106`, `unresolved=0`, `58` HLE calls, `hle_errors=0`, `exit_code=255`, `ExitProcess`, `26.40ms`).
   - OpenSSH key-generation utility (`-t ed25519 -N "" -C al-batch48 -f /tmp/al_batch48/work/al_test_ed25519`): wrote a valid `399`-byte OpenSSH `ed25519` key file with standard OpenSSH header and footer delimiters (`sha256=eb1bb397afe921a316ee381e3d91e4223b5695f6da45ea6d15c3e35f52232434`), then timed out at `15s` before creating `.pub` (same `15s` timeout hit on its `-?` invocation as well as `ssh-keyscan.exe -?`, `ssh-add.exe -?`, and `ssh-agent.exe -?`; noted under Follow-Up Findings).
2. `tporadowski/redis` `v5.0.14.1` (`BSD-3-Clause`, C/C++ MSVC suite; 5 `.exe` targets):
   - **Unlocked all 7 missing `ADVAPI32.dll` imports** (`CreateServiceA`, `GetNamedSecurityInfoA`, `OpenServiceA`, `RegCreateKeyA`, `RegisterServiceCtrlHandlerExA`, `SetNamedSecurityInfoA`, `StartServiceA`) on `redis-server.exe`, `redis-check-aof.exe`, and `redis-check-rdb.exe` (`206/213` -> `213/213`, `unresolved=0`).
   - `redis-cli.exe --version`: exited cleanly (`110/110`, `unresolved=0`, `872` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `39.94ms`).
   - `redis-cli.exe --help`: printed `redis-cli 5.0.14.1 (git:ec77f72d)` and full options listing (`876` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `39.78ms`).
   - `redis-benchmark.exe --help`: printed full benchmark usage manual (`114/114`, `unresolved=0`, `887` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `45.74ms`).
   - `redis-server.exe` (`--version`, `--help`), `redis-check-aof.exe`, and `redis-check-rdb.exe`: now launch past full OS import resolution (`213/213`, `unresolved=0`, `985` / `982` HLE calls, `hle_errors=0`, `wx_violations=0`) and stop at `QForkMasterInit: VirtualAllocEx failed.: The operation completed successfully.` (noted under Follow-Up Findings).
3. `nssm` `2.24` (`Public Domain`, C++ Win32 service manager `win64/nssm.exe`):
   - **Unlocked all 7 missing Win64 OS imports** (`ADVAPI32.dll!EnumServicesStatusW`, `GetServiceDisplayNameW`, `GetServiceKeyNameW`, `InitializeSid`, `LsaEnumerateAccountRights`, `LsaLookupNames`, and `KERNEL32.dll!GetStringTypeA`) moving from `202/209` to `209/209` (`unresolved=0`).
   - `nssm.exe version` and `nssm.exe help`: execute cleanly with zero errors (`62` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=1`, `ExitProcess`, `26.46ms` / `26.75ms`, no stdout attached).
4. `MediaArea/MediaInfo` `25.04` (`BSD-2-Clause`, C++ MSVC media analyzer):
   - `MediaInfo.exe --Version`: printed `MediaInfo Command line, MediaInfoLib - v25.04` (`123/123`, `unresolved=0`, `11,661` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `205.82ms`).
   - `MediaInfo.exe /tmp/al_batch48/work/test_tone.wav`: parsed the real 44.1 kHz mono 16-bit PCM WAV file on disk and printed `Format: Wave`, `Format settings: PcmWaveformat`, `File size: 8.66 KiB`, `Duration: 100 ms`, `Bit rate: 705.6 kb/s`, `Channel(s): 1 channel`, `Sampling rate: 44.1 kHz`, `Bit depth: 16 bits` (`55,461` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `364.58ms`).
5. `nim-lang/Nim` `2.2.2` (`MIT`, Nim/C compiler suite; 10 PE64 `.exe` targets):
   - `nim.exe --version`: printed `Nim Compiler Version 2.2.2 [Windows: amd64]`, `Compiled at 2025-02-06` (`96/96`, `unresolved=0`, `83` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `189.44ms`).
   - `nim.exe --help`: printed full compiler usage manual (`77` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `175.16ms`).
   - `nimble.exe --version`: printed `nimble v0.16.4 compiled at 2025-02-06 02:23:55` (`131/131`, `unresolved=0`, `4,472` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `186.01ms`).
   - `nimgrep.exe --version`: printed `2.0.0` (`124/124`, `unresolved=0`, `140` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `61.71ms`).
   - `nimpretty.exe --version`: printed `0.2` (`125/125`, `unresolved=0`, `122` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `48.13ms`).
   - `nimsuggest.exe --version`: printed `Nim Compiler Version 2.2.2 [Windows: amd64]` (`143/143`, `unresolved=0`, `3,004` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `115.53ms`).
   - `atlas.exe --version`: printed `version: 0.8.0 (sha: 5faec3e9a33afe99a7d22377dd1b45a5391f5504)` (`126/126`, `unresolved=0`, `3,768` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `158.51ms`).
   - `nimgrab.exe` (no args): printed `Usage: nimgrab <url> <file>` (`125/125`, `unresolved=0`, `3,699` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `137.21ms`).
   - `vccexe.exe --version`: printed `Hint: vcvarsall.bat was not found` (`125/125`, `unresolved=0`, `460` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `73.49ms`).
   - `testament.exe --help` and `koch.exe --help`: both resolve `100%` of imports with `hle_errors=0` and exit `1` cleanly after reporting missing sandboxed `hostname` / `lib` directory (`169.86ms` / `73.15ms`).
6. `tenable/terrascan` `v1.19.9` (`Apache-2.0`, Go IaC security scanner):
   - `terrascan.exe version`: printed `version: v1.19.9` (`47/47`, `unresolved=0`, `488,956` relocs, `75,205` SEH entries, `1,545` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `915.68ms`).
   - `terrascan.exe --help`: printed full subcommand and flag manual (`1,576` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `878.43ms`).
7. `sigstore/cosign` `v3.1.7` (`Apache-2.0`, Go container signing CLI):
   - `cosign-windows-amd64.exe --help`: printed complete Cosign CLI reference (`87/87`, `unresolved=0`, `456,270` relocs, `100,438` SEH entries, `1,947` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `1,141.54ms`).

### Skipped 32-Bit (`0x14c` PE32) Archives

Checked during intake and skipped because the official Windows binaries are 32-bit PE32 (`0x14c`): `microsoft/vswhere` `3.1.7` (`vswhere.exe`), `microsoft/cppwinrt` `3.1.261204.4` (`cppwinrt.exe`), Google Android `platform-tools` (`adb.exe`, `fastboot.exe`, etc.), `nim-2.2.2/bin/7zG.exe`, `nim-2.2.2/bin/makelink.exe`, and `nssm-2.24/win32/nssm.exe`.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch48.rs`)

Implemented **24 documented Win64 exports** (pure Rust `std`, zero external crates, zero host service-control, LSA logon/policy, ACL, or user-profile escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`advapi32.dll` (15):** `CreateServiceA`, `EnumServicesStatusW`, `GetNamedSecurityInfoA`, `GetServiceDisplayNameW`, `GetServiceKeyNameW`, `InitializeSid` (pure in-memory `SID` header layout initialization matching the Windows SDK `Revision = 1`, `SubAuthorityCount <= 15`, 6-byte `IdentifierAuthority`, zeroed `SubAuthority` array), `LsaEnumerateAccountRights`, `LsaLookupNames`, `LsaManageSidNameMapping`, `OpenServiceA`, `RegCreateKeyA` (delegated to `default_os_ext().advapi32.reg_create_key`), `RegDeleteKeyExA` (delegated to `default_os_ext().advapi32.reg_delete_key`), `RegisterServiceCtrlHandlerExA`, `SetNamedSecurityInfoA`, and `StartServiceA`.
- **`kernel32.dll` / `kernelbase.dll` (2):** `GetStringTypeA` (widens bounded ANSI bytes to UTF-16 and delegates classification to `sdl3_raylib_wgpu`'s `GetStringTypeW`) and `ScrollConsoleScreenBufferA` (validates pointers and console handle via `cli_batch_ext.is_console_output_handle`, mirroring `ScrollConsoleScreenBufferW`).
- **`secur32.dll` / `sspicli.dll` (5):** `LsaConnectUntrusted`, `LsaDeregisterLogonProcess`, `LsaLogonUser`, `LsaLookupAuthenticationPackage`, and `LsaRegisterLogonProcess` (all return documented `NTSTATUS` failures with nulled output pointers).
- **`userenv.dll` (2):** `LoadUserProfileW` and `UnloadUserProfile` (sandboxed denials with `ERROR_ACCESS_DENIED` / `ERROR_INVALID_HANDLE`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`tporadowski/redis` `v5.0.14.1` `QForkMasterInit`:** All 7 `ADVAPI32.dll` imports are resolved (`213/213`, `unresolved=0`); `redis-server.exe`, `redis-check-aof.exe`, and `redis-check-rdb.exe` exit `1` cleanly after printing `QForkMasterInit: VirtualAllocEx failed.: The operation completed successfully.` (needs `VirtualAllocEx` handling for Redis's Windows heap-mapping allocator).
2. **`PowerShell/Win32-OpenSSH` key-generation utility / `ssh-keyscan.exe` / `ssh-add.exe` / `ssh-agent.exe` `15s` timeout:** The OpenSSH key-generation utility successfully generated a valid `399`-byte OpenSSH `ed25519` key file on disk before blocking prior to writing `.pub`; those 4 tools likely wait on a Win32 console/IPC API or cleanup path after completing work.
3. **`sigstore/cosign` `v3.1.7` `version` subcommand:** `--help` prints cleanly and exits `0` in `1.14s`, while `version` timed out at `25s` (likely checking remote TUF/network or waiting on a thread).
4. **`nssm` `2.24` `version` / `help` output:** Passes `209/209` import resolution and exits `1` cleanly in `26.5ms` with `hle_errors=0`; it emits no stdout under redirected pipes (typical of `nssm` when falling back to GUI/dialog mode or detecting non-console stderr/stdout).

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch48/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `OpenSSH-Win64.zip` | 6,021,393 | `b67ff8becd203502190ec42ac7787c24c2cd3325ed7700485fe7a1c83d2a7957` | BSD / OpenSSH |
| `Redis-x64-5.0.14.1.zip` | 12,617,669 | `018ea18a35876383cbb5f4cd0258adfc87747cf9d619bce1cf73a2e36f720ccf` | BSD-3-Clause |
| `nssm-2.24.zip` | 351,793 | `727d1e42275c605e0f04aba98095c38a8e1e46def453cdffce42869428aa6743` | Public Domain |
| `MediaInfo_CLI_25.04_Windows_x64.zip` | 3,962,746 | `e4dd71f78a2cddce73a299e9d0e807b47f2daea270d6cd365537838b0393d175` | BSD-2-Clause |
| `nim-2.2.2_x64.zip` | 26,579,450 | `8359f3cafe874f235f8875ff12f842ece57b139bb8b6971a48f1344b08702901` | MIT |
| `terrascan_1.19.9_Windows_x86_64.tar.gz` | 26,057,669 | `e7c876fbbf563844ed016f2e636e4911c9693952a17bec69fd937c75f392cd3b` | Apache-2.0 |
| `cosign-windows-amd64.exe` | 193,268,736 | `be12bfd0f59136ea1c044edbca976a15b448a931239c58e020edc90dd6721695` | Apache-2.0 |

### Key Extracted Binaries, Support DLLs, and Verified Test Artifacts

- `openssh/OpenSSH-Win64/libcrypto.dll` (`1,801,032` B): `b4cbfd202d52ec0f094bfa328414c74b05b51234df95d2eb42e5fdb47160c9b5`
- `openssh/OpenSSH-Win64/ssh.exe` (`1,500,960` B): `ee115a1b833261034dcb2e5b862e6571f6dcedc084c555ea0df45ae7fd42c5e0`
- `openssh/OpenSSH-Win64/` key-generation utility (`990,000` B): `a7370caccfe212af57f10f0b87e366a8977139dc08146106d2b80d1433b85b38`
- `openssh/OpenSSH-Win64/scp.exe` (`436,000` B): `41f0f40a823d3f1b105778492cf7d9c004b4e01fec3025aa7fe1140b4deec02b`
- `openssh/OpenSSH-Win64/sftp.exe` (`462,640` B): `726cafe6c451cd725b7e7c3bf0ffbe08197e27d9482af6302999d60537b29f67`
- `openssh/OpenSSH-Win64/ssh-keyscan.exe` (`858,400` B): `069c4ce7ee3ab94e3db4fd8ef5ee053190b769c7c661ee1ee1bb346112fc6476`
- `openssh/OpenSSH-Win64/ssh-add.exe` (`729,392` B): `d374788249c32da4f48dc28b6dec4bce355456cc700a29031f5247f1b41649b5`
- `openssh/OpenSSH-Win64/ssh-agent.exe` (`666,912` B): `642cd33a2983217eaab99e41dc38e9a2988bc2568460e61fffcb66360bdf7f11`
- `openssh/OpenSSH-Win64/sshd.exe` (`890,672` B): `00d61610a0965b42cc9a9cd401dae8983fe77d5394697f074d776bb68ce6ff0a`
- `openssh/OpenSSH-Win64/sshd-session.exe` (`1,466,168` B): `c4c664eac726e23d82f6ff0039298b8f04457f38a7527669f10e2ae067268a1f`
- `openssh/OpenSSH-Win64/sshd-auth.exe` (`1,016,624` B): `6f1e5e4e8f245fa2f2884429ac26c458e3c6e102fa95b8ae629185688e49ba56`
- `openssh/OpenSSH-Win64/sftp-server.exe` (`382,264` B): `5f5df08dfa1fb659d0f6eb96f0f942c2bd0852670ba79ff9107578142568e2cf`
- `openssh/OpenSSH-Win64/ssh-shellhost.exe` (`192,816` B): `536c16069098ac9570f3b1ad3a2573fbc66045a09e76ff44b7890748a859c4ca`
- `openssh/OpenSSH-Win64/ssh-pkcs11-helper.exe` (`622,368` B): `c728d4659292abeff3f8f6f5352f6e7bb8da1fcde9c8bae0d3ba3cad1407baba`
- `openssh/OpenSSH-Win64/ssh-sk-helper.exe` (`765,224` B): `eb242acb4647683339e525016339ead9189f69b596856f2a647a596596b18cde`
- `redis/redis-server.exe` (`1,856,000` B): `79cd623a9999d75e944e8d2509547ddeee67a2c6c7b88d11d1137eb57fec10a0`
- `redis/redis-cli.exe` (`628,224` B): `8bf7f1611f5df9b7d5a8d3af9bf8ad75510708e1ec02dfa092de928b76e7acfc`
- `redis/redis-benchmark.exe` (`459,264` B): `e6296e1173671bf18b480a7a6632ef8e4dccccd797eb74128668be4aa91a26f5`
- `redis/redis-check-aof.exe` (`1,856,000` B): `79cd623a9999d75e944e8d2509547ddeee67a2c6c7b88d11d1137eb57fec10a0`
- `redis/redis-check-rdb.exe` (`1,856,000` B): `79cd623a9999d75e944e8d2509547ddeee67a2c6c7b88d11d1137eb57fec10a0`
- `nssm/nssm-2.24/win64/nssm.exe` (`331,264` B): `f689ee9af94b00e9e3f0bb072b34caaf207f32dcb4f5782fc9ca351df9a06c97`
- `mediainfo/MediaInfo.exe` (`8,834,424` B): `8b4a63718a4d65ff80a3fcfecf897c7a484bacb0c20e10049294133b219a65e8`
- `nim/nim-2.2.2/bin/nim.exe` (`9,932,347` B): `4e64416815047243b301c2c4fb8621ed82e910c83aa17e91b9963bc75a1ba6ac`
- `nim/nim-2.2.2/bin/nimble.exe` (`2,656,237` B): `c1ca952519276d55bf367465bab0bdc64bc7b40298f248c85db1ef54d0d7cbb6`
- `nim/nim-2.2.2/bin/nimgrep.exe` (`871,781` B): `81797e876e4da491a7d3d8ed77a545c1e7bedab9c92eea4d2326be073136d29e`
- `nim/nim-2.2.2/bin/nimpretty.exe` (`984,616` B): `d0e62bd2e60626934eb68c289fa75855dadef8cad3257365a7ee82808cc961c9`
- `nim/nim-2.2.2/bin/nimsuggest.exe` (`5,065,204` B): `d5c604f05d7d6310f70e81c0b1cc575ff3cf26756d74c9a3c2a3509c97eff2a2`
- `nim/nim-2.2.2/bin/atlas.exe` (`1,753,431` B): `0156ab56c665c9d903172197bfddf6b7e1837f61ab983d230f45e57775539124`
- `nim/nim-2.2.2/bin/nimgrab.exe` (`481,678` B): `946ca241c5b73bf4a91c1dd113efdd0f3feeae4854fc8ae08db27137379f2382`
- `nim/nim-2.2.2/bin/vccexe.exe` (`394,016` B): `6b1c29f6a35b040fda0592409446816ca1aa0689356736ad5d067640d5e9979f`
- `nim/nim-2.2.2/bin/testament.exe` (`1,709,574` B): `8c96f66880fa314d74aac105bd73ce7ed29a75fa2c17e607d6d54bc657c7c407`
- `nim/nim-2.2.2/koch.exe` (`1,124,822` B): `258786705ad31f3107a4eecb16d19761ca463a621b5615cb4f901c2cc34b0f98`
- `terrascan/terrascan.exe` (`86,772,224` B): `3de99fab025e299c5423082c548f66685689f9bf9dc140ccedf108b4544eb13e`
- `work/test_tone.wav` (`8,864` B): `32f6e686d5c63d3c543a4b214a36bcc6cbcedbc526e5a48bd60a92bc10b3dec9`
- `work/al_test_ed25519` (`399` B, generated on Linux by the OpenSSH key-generation utility): `eb1bb397afe921a316ee381e3d91e4223b5695f6da45ea6d15c3e35f52232434`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`FMT_CHECK_PASS`, `0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`CLIPPY_PASS`, `0` warnings; `46.94s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch48`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (re-run after wording cleanup).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (re-run after wording cleanup).
- Cleanup:
  - `/tmp/al_batch48` removed inside WSL and verified absent (`CLEANUP_OK`).
