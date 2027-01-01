# Entry #954: M12 Batch 59 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry954-m12-batch59`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **50 new documented Win64 OS/CRT/MSVC/COM/OLEAUT32/Shlwapi/WinINet/Crypt32/EventLog/WinTrust/WTS exports plus 4 `ncrypt.dll` forwarders to existing `bcrypt.rs` implementations** in `crates/al-hle/src/win64_os_ext/human_cpp_batch59.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`, including a new `dbgeng.dll` arm), and **16 verified `OLEAUT32.dll` ordinal mappings** (`#17`, `#18`, `#19`, `#20`, `#23`, `#24`, `#37`, `#41`, `#44`, `#77`, `#147`, `#162`, `#164`, `#183`, `#228`, `#323`) in `crates/al-hle/src/resolver.rs` (reusing 9 already-implemented exports from `oleaut32_com.rs` and `gui_apps_batch2.rs`). It also reuses `ucrt_cli_ext::format_ucrt_printf`, `cli_batch8_ext::hle_convert_string_sd_to_sd_w`, `gui_apps_batch12::hle_convert_string_sid_to_sid_w`, and `bcrypt::lookup_export`.

It live-verifies **10 strictly permissive (`MIT` / `Apache-2.0` / `ISC`)** official, unmodified Windows x64 open-source releases (13 audited PE64 binaries, zero overlap with Batches 1-58 across all prior devlog entries, unpacked strictly inside `/tmp/al-m12-batch59/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `osquery/osquery` `5.24.1` (`Apache-2.0 OR GPL-2.0-only`, using `Apache-2.0`, C++ MSVC SQL OS analytics engine, `27.5 MB` each):
   - **Unlocked `osqueryi.exe` and `osqueryd.exe`** from `581/605` (`unresolved=24`) to **`605/605` (`unresolved=0`)**, including `amd_rewritten=2` AMD-only instruction rewrites (`102,952` relocs, `61,975` SEH entries, `4` TLS callbacks).
   - `osqueryi.exe --version`: printed `osqueryi.exe version 5.24.1` (`19,210` HLE calls, `dyn_load=9`, `dyn_proc=21`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `394.09ms`).
   - `osqueryi.exe --help`: printed full CLI flag reference (`20,667` stdout bytes, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `769.4ms` wall).
   - `osqueryi.exe --json "SELECT 1+2 AS sum, upper('hello') AS msg;"`: returned `[{"msg":"HELLO","sum":"3"}]` (`198,265` HLE calls, `dyn_load=9`, `dyn_proc=26`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,053.06ms`).
   - `osqueryi.exe --json "SELECT version FROM osquery_info;"`: returned `[{"version":"5.24.1"}]` (`198,483` HLE calls, `bcrypt.dll=6`, `ole32.dll=3`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,030.05ms`).
   - `osqueryi.exe --json "SELECT sqlite_version() AS sv;"`: returned `[{"sv":"3.42.0"}]` (`198,238` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,031.64ms`).
   - `osqueryd.exe --version`: printed `osqueryd.exe version 5.24.1` (`19,210` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `399.98ms`).
2. `kristoff-it/zine` `v0.14.1` (`MIT`, Zig static site generator, `164.0 MB`):
   - **Unlocked `zine.exe`** from `137/138` (`unresolved=1`: `ADVAPI32.dll!EnumDynamicTimeZoneInformation`) to **`138/138` (`unresolved=0`)** (`65,266` relocs, `3,843` SEH entries, `2` TLS callbacks).
   - `--version`: printed `0.14.1` on stderr (`57` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `284.03ms`).
   - `--help`: printed full Zine command and option reference (`889` stderr bytes, `57` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `298.39ms`).
3. `kristoff-it/superhtml` `v0.7.1` (`MIT`, Zig HTML validator, formatter, and LSP, `3.3 MB`):
   - `version`: printed `0.7.1` (`63/63`, `unresolved=0`, `42,466` relocs, `1,167` SEH entries, `73` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `51.06ms`).
   - `check sample.html`: validated well-formed HTML (`82` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `52.38ms`).
   - `check bad.html`: caught unclosed `<p>` tag and printed `bad.html:0:33: missing end tag` (`131` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `56.94ms`).
   - `fmt sample.html`: formatted valid HTML cleanly (`82` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `56.95ms`).
4. `pragtical/pragtical` `v3.17.0` (`MIT`, C + LuaJIT + SDL desktop code editor and C plugin manager `ppm`):
   - `pragtical.exe --version`: printed `3.17.0-jit` (`429/429`, `unresolved=0`, `11,486` relocs, `19,897` SEH entries, `86,332` HLE calls, `dyn_load=13`, `dyn_proc=537`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,024.44ms`).
   - **Unlocked `ppm.x86_64-windows.exe`** from `308/310` (`unresolved=2`: `api-ms-win-core-path-l1-1-0.dll!PathAllocCombine`, `msvcrt.dll!_snprintf_s`) to **`310/310` (`unresolved=0`)**.
   - `ppm.x86_64-windows.exe --version`: printed `2.0.1-x86_64-windows` (`17,489` HLE calls, `msvcrt.dll=45,062` tracked calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `136.70ms`).
   - `ppm.x86_64-windows.exe --help`: printed full CLI usage before waiting on interactive `"You can close this window by pressing Enter."` prompt (timed out at `20s`).
5. `axllent/mailpit` `v1.35.1` (`MIT`, Go `go1.27.5` SMTP/Web email testing server, `29.9 MB`):
   - `version --no-release-check`: printed `mailpit.exe v1.35.1 compiled with go1.27.5 on windows/amd64` (`48/48`, `unresolved=0`, `90,198` relocs, `21,201` SEH entries, `1,098` HLE calls, `dyn_load=17`, `dyn_proc=38`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `242.91ms`).
   - `--help`: printed full CLI usage (`8,323` stdout bytes, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `407.6ms` wall).
6. `gotify/server` `v3.2.0` (`MIT`, Go `go1.27.4` push notification server, `36.6 MB`):
   - `version`: printed `Version: 3.2.0`, commit `f9b1bc6572545ab1aaec99c5d928d7708711233b`, and full Go build metadata (`7,049` stdout bytes, `151/151`, `unresolved=0`, `141,328` relocs, `32,443` SEH entries, `2` TLS callbacks, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `572.7ms` wall).
   - `--help`: printed full CLI usage (`608` HLE calls, `dyn_load=11`, `dyn_proc=22`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `312.07ms`).
7. `aduros/wasm4` `v2.7.1` (`ISC`, WebAssembly retro runtime CLI `w4.exe`, `39.9 MB`):
   - `--version`: printed `2.7.1` (`384/384`, `unresolved=0`, `63,750` relocs, `76,433` SEH entries, `1` TLS callback, `101,318` HLE calls, `dyn_load=13`, `dyn_proc=74`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `599.07ms`).
   - `--help`: printed full `w4` CLI reference (`1,599` stdout bytes, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `889.1ms` wall).
8. `winsw/winsw` `v2.15.0` (`MIT`, single-file `.NET` CoreCLR Windows service wrapper `WinSW-x64.exe`, `18.8 MB`):
   - **Unlocked all 22 remaining CoreCLR imports** (from `441/463`, `unresolved=22` to **`463/463`, `unresolved=0`**; `15,832` relocs, `18,440` SEH entries, `2` TLS callbacks), closing Entry #950 Follow-Up #1 across `WinSW-x64.exe`, `pwsh/coreclr.dll`, and `sbom-tool-win-x64.exe`.
   - `WinSW-x64.exe version` / `--help`: executed **`14,272` HLE calls** (`hle_errors=0`, `wx_violations=0`, `208.27ms`) including `ole32.dll=1`, `ucrtbase.dll=553`, and `api-ms-win-crt-string-l1-1-0.dll=3,044` before raising a C++ exception (`0xe06d7363` via `RaiseException`).
9. `TileDB-Inc/TileDB` `2.30.1` (`MIT`, C++ MSVC multi-dimensional scientific array database `tiledb.dll`, `20.9 MB`):
   - **Advanced `tiledb.dll`** from `643/679` (`35` unique unresolved runtime imports) to **`658/679` (`20` unique unresolved runtime imports, all inside `webservices.dll`)** by resolving all 15 non-`webservices.dll` missing imports across `msvcp140`, `ncrypt` (forwarding 4 `BCrypt*` exports to `bcrypt.rs`), `shlwapi`, and `wininet`.
10. `lucasg/Dependencies` `v1.11.1` (`MIT`, C++/C# PE dependency inspector):
    - `Dependencies.exe` (`25,600` B, managed wrapper): `0` native imports (`100.0%`).
    - `ClrPhlib.dll` (`781,312` B, native C/C++ PE parser): `224/281` Linux HLE handled (`57` unresolved: `mscoree.dll!_CorDllMain`, `ADVAPI32` LSA APIs, low-level `ntdll` `Nt*`/`Rtl*` APIs, and `VCRUNTIME140!__FrameUnwindFilter`).

## New Win64 Exports and Ordinal Mappings

Implemented **50 unique new exports plus 4 `ncrypt.dll` forwarders to existing `bcrypt.rs` exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch59.rs` (pure Rust `std`, zero external crates, zero host escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`advapi32.dll` (4):** `EnumDynamicTimeZoneInformation` (reports UTC `DYNAMIC_TIME_ZONE_INFORMATION`, unlocks `zine.exe`), `AddAccessDeniedAce`, `ConvertStringSecurityDescriptorToSecurityDescriptorA` (delegates to `cli_batch8_ext::hle_convert_string_sd_to_sd_w`), `ConvertStringSidToSidA` (delegates to `gui_apps_batch12::hle_convert_string_sid_to_sid_w`).
- **`api-ms-win-core-path-l1-1-0.dll` / `kernel32.dll` / `kernelbase.dll` (1):** `PathAllocCombine` (canonical module name maps to `kernel32.dll` in `al-loader/src/apiset.rs`; allocates via `cli_batch8_ext::alloc_local_zeroed`, unlocks `ppm.x86_64-windows.exe`).
- **`msvcrt.dll` / `ucrtbase.dll` (1):** `_snprintf_s` (reuses `ucrt_cli_ext::format_ucrt_printf`, supports `_TRUNCATE` and `ERANGE`/`EINVAL` handling, unlocks `ppm.x86_64-windows.exe`).
- **`ole32.dll` / `combase.dll` (9):** `CoGetContextToken`, `CoGetObjectContext`, `CoGetMarshalSizeMax`, `CoMarshalInterface`, `CoUnmarshalInterface`, `CoReleaseMarshalData`, `CoRegisterInitializeSpy`, `CoRevokeInitializeSpy`, `CoWaitForMultipleHandles`.
- **`oleaut32.dll` (7 new + 9 existing mapped by ordinal):** `SafeArrayAllocDescriptorEx` (`#41`), `SafeArrayAllocData` (`#37`), `SafeArraySetRecordInfo` (`#44`), `QueryPathOfRegTypeLib` (`#164`), `LoadTypeLibEx` (`#183`), `VarCyFromDec` (`#228`), `GetRecordInfoFromTypeInfo` (`#323`).
- **`crypt32.dll` (4):** `CertEnumSystemStore`, `CertEnumSystemStoreLocation`, `CryptFindLocalizedName`, `CryptFindOIDInfo`.
- **`dbgeng.dll` (1, new `mod.rs` arm):** `DebugCreate`.
- **`kernel32.dll` / `kernelbase.dll` (2):** `GetFirmwareEnvironmentVariableA`, `K32GetProcessImageFileNameW`.
- **`ntdll.dll` (1):** `RtlCompareUnicodeString`.
- **`secur32.dll` / `sspicli.dll` (1):** `QueryCredentialsAttributesA`.
- **`setupapi.dll` (1):** `SetupDiSetDeviceInstallParamsW`.
- **`user32.dll` (1):** `GetUserObjectSecurity`.
- **`wevtapi.dll` (2):** `EvtSeek`, `EvtSubscribe`.
- **`wintrust.dll` (2):** `CryptCATAdminCalcHashFromFileHandle`, `WTHelperCertIsSelfSigned`.
- **`wtsapi32.dll` (2):** `WTSEnumerateSessionsExW`, `WTSFreeMemoryExW`.
- **`msvcp140.dll` (3):** `??_D?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAAXXZ`, `?readsome@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_JPEAD_J@Z`, `?register_callback@ios_base@std@@QEAAXP6AXW4event@12@AEAV12@H@ZH@Z`.
- **`ncrypt.dll` (4 forwarders to `bcrypt.rs`):** `BCryptExportKey`, `BCryptFinalizeKeyPair`, `BCryptGenerateKeyPair`, `BCryptVerifySignature`.
- **`shlwapi.dll` (5):** `PathIsURLA`, `PathIsUNCA`, `PathGetDriveNumberA`, `PathCreateFromUrlA`, `UrlCreateFromPathA`.
- **`wininet.dll` (3):** `HttpSendRequestExA`, `HttpEndRequestA`, `InternetWriteFile`.

### New `OLEAUT32.dll` Ordinal Mappings (`crates/al-hle/src/resolver.rs`)

Added **16 verified ordinals**: `#17` (`SafeArrayGetDim`), `#18` (`SafeArrayGetElemsize`), `#19` (`SafeArrayGetUBound`), `#20` (`SafeArrayGetLBound`), `#23` (`SafeArrayAccessData`), `#24` (`SafeArrayUnaccessData`), `#37` (`SafeArrayAllocData`), `#41` (`SafeArrayAllocDescriptorEx`), `#44` (`SafeArraySetRecordInfo`), `#77` (`SafeArrayGetVartype`), `#147` (`VariantChangeTypeEx`), `#162` (`LoadRegTypeLib`), `#164` (`QueryPathOfRegTypeLib`), `#183` (`LoadTypeLibEx`), `#228` (`VarCyFromDec`), `#323` (`GetRecordInfoFromTypeInfo`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`WinSW-x64.exe` `.NET` CoreCLR C++ exception (`0xe06d7363`):** After resolving all 22 remaining CoreCLR imports (`463/463`), `WinSW-x64.exe` ran `14,272` HLE calls (`hle_errors=0`) before throwing a C++ exception (`RaiseException`, `0xe06d7363`). Investigating the thrown exception site in `coreclr` runtime initialization (and re-testing `pwsh.exe` and `sbom-tool`) is the next step for full `.NET` execution on Linux.
2. **`tiledb.dll` remaining `webservices.dll` (20 exports) + `_aligned_realloc`:** All 15 non-`webservices.dll` imports are now resolved; remaining gaps are the Windows Web Services XML reader/writer APIs (`WsCreateError`, `WsCreateHeap`, `WsCreateReader`, `WsCreateWriter`, `WsCreateXmlBuffer`, `WsFree*`, `WsGetReader*`, `WsReadNode`, `WsSetInput`, `WsSetOutputToBuffer`, `WsWrite*`) plus `api-ms-win-crt-heap-l1-1-0.dll!_aligned_realloc` reported in the static inspect sample.
3. **`ClrPhlib.dll` (`lucasg/Dependencies`, `224/281`):** Remaining `57` imports include `mscoree.dll!_CorDllMain`, `ADVAPI32` LSA account/privilege APIs, low-level `ntdll` `Nt*`/`Rtl*` native APIs, and `VCRUNTIME140.dll!__FrameUnwindFilter`.
4. **`ppm.x86_64-windows.exe --help`:** Printed full CLI usage and waited on an interactive `"You can close this window by pressing Enter."` prompt.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al-m12-batch59/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `WinSW-x64.exe` | 18,845,338 | `224bc2a25e9a7897cd465fa77e1e042d8fe317e48ab45c6f8ae1f15452f8f99a` | MIT |
| `dependencies.zip` | 4,402,545 | `7d22dc00f1c09fd4415d48ad74d1cf801893e83b9a39944b0fce6dea7ceaea99` | MIT |
| `gotify.zip` | 13,311,120 | `c1da8d76b435777aa6bc3643c31bcec9e6f1152a7fbd397228d0898c9255516d` | MIT |
| `mailpit.zip` | 11,399,149 | `9d2c3cff5066130b4ec441a6d4e8bc53bc291ad9eaaab640ae120f912d708d27` | MIT |
| `osquery.zip` | 19,799,491 | `a71d6d3f57b9fb051988c341fd5186c548fcf83bc94f73cc2cc0a83d702391e9` | Apache-2.0 OR GPL-2.0-only |
| `pragtical.zip` | 11,942,553 | `662b97406bd6f3aaaaf7cfbcca38b45b5b3aad34a10fa67d0910991bde363103` | MIT |
| `superhtml.zip` | 917,878 | `c4b7aa3540a6000deed2659abeda6ce32142f150d33cbf229978d7faf3a130a1` | MIT |
| `tiledb.zip` | 6,731,343 | `6a997bd1ec3dd52569da704ce0ceac4e4b547a603feb5edb41617b5b9c4909bb` | MIT |
| `wasm4.zip` | 16,613,113 | `6e347dc8ed9e8d980973f278dcf3d9911fc480c0804ff9ce8938dad305464bf7` | ISC |
| `zine.zip` | 14,837,596 | `9a386b0796daf7a07b8e46abb26760d60402c96fe4dd786ae99b5c34e3c68c1e` | MIT |

### Extracted Key PE64 Binaries

- `pragtical/pragtical/pragtical.exe` (`8,828,416` B): `125323bb797974cf3000c92ce6ae6818fbc7faabd9fede917ca4f16dbbb56b2f`
- `pragtical/pragtical/data/plugins/plugin_manager/ppm.x86_64-windows.exe` (`3,555,328` B): `f50d7a2253c16faba40cd85afa181ff410298fd890cac88d4186364d844797e1`
- `superhtml/superhtml.exe` (`3,262,464` B): `d1862ddcc408cb2c52cb23a922dc49929573a504fa1eac06fd98db7eab4cf41b`
- `zine/zine.exe` (`163,984,896` B): `16948b7d00a020fea9fe1ecab6f1f6cc5801e79a54c8e55f23f2fe48584834ea`
- `osquery/osquery-5.24.1.windows_x86_64/Program Files/osquery/osqueryi.exe` (`27,509,608` B): `3df132e4531bfd4e897f5768b272cc0360045c9777cdfc147073e395d2e1d295`
- `osquery/osquery-5.24.1.windows_x86_64/Program Files/osquery/osqueryd/osqueryd.exe` (`27,509,616` B): `fd7a974274f519387936f5f46a8e23e392a379861e65b633d02b74b8e404ebaa`
- `tiledb/bin/tiledb.dll` (`20,888,064` B): `bc5da844ff2dab76454c5253ecaa732cc6a47894d2478d1a510629d5e0204387`
- `mailpit/mailpit.exe` (`29,872,640` B): `2b51b1e3b143c70c2b22ea7b8f4c44f269152f107659f9ecbb1b044a07a9173e`
- `gotify/gotify-windows-amd64.exe` (`36,570,112` B): `f50ad031811b938df3c5b4a9d66e50a083dbc78b5dba2b8de0c3fa48fb340d56`
- `wasm4/w4.exe` (`39,889,022` B): `d436766bafe426de169bc380f7504f97aa82d6124c16924c57753a4d516ca1f0`
- `dependencies/ClrPhlib.dll` (`781,312` B): `269f8b4fd5093245ffe2b4777cad0ec0e3d113ccccbcaa23e5bc9c86c460474c`
- `dependencies/Dependencies.exe` (`25,600` B): `893d4bfdb94247c88e563d765f6d547fafc8e93f7ecf9f1d17b5dbc0ebd40261`
- `winsw/WinSW-x64.exe` (`18,845,338` B): `224bc2a25e9a7897cd465fa77e1e042d8fe317e48ab45c6f8ae1f15452f8f99a`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `36.22s`).
  - `cargo test -p al-hle --lib -j 3`: passed (`1393 passed; 0 failed; 1 ignored; 11.27s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`43.52s`).
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2363` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al-m12-batch59` removed inside WSL and verified absent (`CLEANUP_OK: True`).
  - `Cargo.lock` unchanged (`0` external crates).
