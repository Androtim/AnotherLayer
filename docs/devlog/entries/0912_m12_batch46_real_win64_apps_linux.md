# Entry #912: M12 Batch 46 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry912-m12-batch46`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **23 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch46.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`) and **3 documented DLL ordinal mappings** in `crates/al-hle/src/resolver.rs` (`aclui.dll!#1` -> `CreateSecurityPage`, `comctl32.dll!#345` -> `TaskDialogIndirect`, and `shlwapi.dll!#176` -> `IUnknown_QueryService`).

It live-verifies **12 strictly permissive (MIT / BSD-2-Clause / Apache-2.0)** official, unmodified Windows x64 open-source releases (**15 PE64 `.exe` targets tested**, zero overlap with Batches 1-45, unpacked strictly inside `/tmp/al_batch46/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C Win32 GUI/CLI tools and Go utilities. Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `EpicGames/raddebugger` `v0.9.30-alpha` (`MIT`, C Win32 GUI debugger):
   - `raddbg.exe --help`: **unlocked all 10 missing static imports (`280/280`, `unresolved=0`)** across `COMCTL32.dll!#345` (`TaskDialogIndirect`, already implemented in `comctl_comdlg_imm_ext.rs`), `KERNEL32.dll`, and `SHLWAPI.dll!wnsprintfW`. Executed **55,700 HLE calls** (`KERNEL32.dll=53206`, `SHELL32.dll=2`, `advapi32.dll=3`, `kernel32.dll=1966`, `ole32.dll=1`, `user32.dll=1`, `winhttp.dll=2`, `ws2_32.dll=4`, `6` `dyn_load`, `13` `dyn_proc`, `hle_errors=0`, `wx_violations=0`, `587.72ms`), displayed the full RAD Debugger CLI help dialog, and exited cleanly (`exit_code=0`, `ExitProcess`).
2. `square/ghostunnel` `v1.12.1` (`Apache-2.0`, Go TLS proxy):
   - `ghostunnel-windows-amd64.exe --version`: **unlocked the 1 missing static import (`112/112`, `unresolved=0`)** (`CRYPT32.dll!CertFindChainInStore`), printed `rev v1.12.1 built with go1.27.5 (pkcs11: true, keychain: true)` (`779` HLE calls, `hle_errors=0`, `wx_violations=0`, `340.97ms`, `exit_code=0`).
   - `ghostunnel-windows-amd64.exe --help`: printed full CLI usage including `server`, `client`, and `service` commands (`1,002` HLE calls, `hle_errors=0`, `wx_violations=0`, `386.29ms`, `exit_code=0`).
3. `hfiref0x/WinObjEx64` `v2.1.2` (`BSD-2-Clause`, C Win32 Object Manager explorer):
   - `WinObjEx64.exe`: **unlocked all 13 non-`ntdll.dll` missing imports** across `ACLUI.dll!#1` (`CreateSecurityPage`), `ADVAPI32.dll`, `COMCTL32.dll`, `KERNEL32.dll`, `SHLWAPI.dll!#176` (`IUnknown_QueryService`), and `USER32.dll`. Total unresolved imports dropped from `97` across `7` DLLs to `84` across `1` DLL (`ntdll.dll` native APIs only, documented under Follow-Up Findings).
4. `square/certstrap` `v1.4.1` (`Apache-2.0`, Go X.509 CA utility):
   - `--version`: printed `certstrap version 1.4.1` (`48/48`, `unresolved=0`, `310` HLE calls, `exit_code=0`, `100.75ms`).
   - `init --common-name AnotherLayerBatch46CA --passphrase testpass --expires "1 year"`: generated real encrypted CA key (`AnotherLayerBatch46CA.key`, `3,311` B), self-signed X.509 cert (`AnotherLayerBatch46CA.crt`, `1,793` B), and CRL (`AnotherLayerBatch46CA.crl`, `958` B) (`5,088` HLE calls, `bcryptprimitives.dll=3249`, `hle_errors=0`, `exit_code=0`, `1,180.68ms`).
   - `request-cert --common-name node1.local --passphrase nodepass`: generated real encrypted node key (`node1.local.key`, `1,743` B) and CSR (`node1.local.csr`, `895` B) (`1,271` HLE calls, `bcryptprimitives.dll=525`, `hle_errors=0`, `exit_code=0`, `196.11ms`).
   - `sign node1.local --CA AnotherLayerBatch46CA`: cleanly surfaced a Windows file-permission check gap (`permissions too lax ... required no more than -r--r--r--, found -rw-rw-rw-`, even after `chmod 0444`), noted under Follow-Up Findings.
5. `0xERR0R/blocky` `v0.39.0` (`Apache-2.0`, Go DNS proxy): `version` (`Version: v0.39.0`, `Build time: 20261223-124707`, `Architecture: amd64`, `50/50`, `unresolved=0`, `47,195` SEH entries, `1,818` HLE calls, `exit_code=0`, `585.35ms`).
6. `fullstorydev/grpcui` `v1.5.4` (`MIT`, Go gRPC web UI CLI): `--help` (`46/46`, `unresolved=0`, `729` HLE calls, `exit_code=0`, `416.15ms`) and `-version` (`grpcui.exe v1.5.4`, `740` HLE calls, `exit_code=0`, `343.24ms`).
7. `stackrox/kube-linter` `v0.8.3` (`Apache-2.0`, Go): `version` (`0.8.3`, `48/48`, `unresolved=0`, `50,367` SEH entries, `1,851` HLE calls, `exit_code=0`, `660.24ms`) and `checks list` (printed full check catalog, `2,965` HLE calls, `exit_code=0`, `551.46ms`).
8. `gogs/gogs` `v0.14.4` (`MIT`, Go Git service): `--version` (`Gogs version 0.14.4`, `48/48`, `unresolved=0`, `41,671` SEH entries, `1,346` HLE calls, `exit_code=0`, `703.75ms`) and `--help` (printed full command list, `1,248` HLE calls, `exit_code=0`, `466.77ms`).
9. `derailed/popeye` `v0.22.1` (`Apache-2.0`, Go): `version` (`Version: 0.22.1`, `Commit: 35b554961dcdabfa7aba6bd070673c6c24c70884`, `46/46`, `unresolved=0`, `76,098` SEH entries, `1,494` HLE calls, `exit_code=0`, `855.59ms`).
10. `v2fly/v2ray-core` `v5.53.0` (`MIT`, Go): `version` (`V2Ray 5.53.0 ... go1.26.1 windows/amd64`, `48/48`, `unresolved=0`, `38,794` SEH entries, `770` HLE calls, `exit_code=0`, `455.86ms`).
11. `peco/peco` `v0.6.0` (`MIT`, Go interactive filter): `46/46` imports (`unresolved=0`, `335`-`398` HLE calls, `hle_errors=0`, `wx_violations=0`, `78.07ms`-`113.91ms`). Printed full usage text, then exited `1` because `go-flags` parsed the leading `/` of the Linux `argv[0]` path (`tmp/al_batch46/ext/peco/peco.exe`) as a flag prefix.
12. `HaxeFoundation/neko` `v2-4-1` (`MIT`, with Boehm GC and BSD PCRE; 4 executables tested: `neko.exe`, `nekoc.exe`, `nekoml.exe`, `nekotools.exe`): all 4 binaries loaded with bundled `neko.dll` and `gcmt-dll.dll`, ran `36` tracked HLE calls (`hle_errors=0`, `wx_violations=0`), and hit a read access violation inside Boehm GC stack scanning at `gcmt-dll.dll+0xc9a0` (documented under Follow-Up Findings).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch46.rs`)

Implemented **23 documented Win64 exports** (pure Rust `std`, zero external crates, zero host process debugging, credential/LSA, certificate-store, firmware NVRAM, or window-station escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`, plus **3 ordinal mappings** in `crates/al-hle/src/resolver.rs`:

- **`aclui.dll` (1 + ordinal `#1`):** `CreateSecurityPage` (sandboxed null return with `ERROR_NOT_SUPPORTED`).
- **`advapi32.dll` (3):** `LookupPrivilegeNameW` (maps documented standard Windows privilege LUIDs with exact two-call buffer sizing), `LsaFreeMemory` (no-op returning `NTSTATUS_SUCCESS`), and `LsaLookupSids` (zeros out pointers, returns `STATUS_NONE_MAPPED` under sandbox).
- **`comctl32.dll` (1; plus ordinal `#345` -> existing `TaskDialogIndirect`):** `ImageList_LoadImageW` (validates parameters, returns null with `ERROR_RESOURCE_TYPE_NOT_FOUND` in headless mode).
- **`crypt32.dll` (1):** `CertFindChainInStore` (sandboxed null return with `CRYPT_E_NOT_FOUND`).
- **`kernel32.dll` / `kernelbase.dll` (10):** `ContinueDebugEvent`, `DebugActiveProcess`, `DebugActiveProcessStop`, `GetFirmwareEnvironmentVariableW` (sandboxed `ERROR_INVALID_FUNCTION`), `GetXStateFeaturesMask` (reports baseline `0` mask), `InitializeContext` (implements exact Win64 16-byte aligned 1,232-byte `CONTEXT` two-call sizing protocol and writes `ContextFlags` at `0x30`), `LocateXStateFeature`, `RtlCompareMemory` (bounded matching prefix byte scan), `SetXStateFeaturesMask`, and `WaitForDebugEvent`.
- **`shlwapi.dll` (2 + ordinal `#176`):** `IUnknown_QueryService` (zeros out pointer, returns `E_FAIL` on null else `E_NOINTERFACE`) and `wnsprintfW` (bounded UTF-16 Win64 formatter with width/zero-padding and strict `-1` truncation return).
- **`user32.dll` (5):** `CloseWindowStation`, `DefDlgProcW` (delegates to `user32.dll!DefWindowProcW`), `EnumDesktopsW`, `OpenDesktopW`, and `OpenWindowStationW`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`hfiref0x/WinObjEx64` `v2.1.2` (`BSD-2-Clause`, C Win32):** All 13 non-`ntdll.dll` imports now resolve (`0` missing outside `ntdll.dll`); `84` native `ntdll.dll` exports remain (`LdrResSearchResource`, `NtOpenDirectoryObject`, `NtQueryDirectoryObject`, `NtQueryVirtualMemory`, `RtlCreateHeap`, `RtlImageNtHeaderEx`, `RtlValidSid`, etc.).
2. **`HaxeFoundation/neko` `v2-4-1` (`MIT`, C VM):** All 4 executables (`neko.exe`, `nekoc.exe`, `nekoml.exe`, `nekotools.exe`) faulted on a read at `gcmt-dll.dll+0xc9a0` during Boehm GC startup stack-range scanning (`RIP=gcmt-dll.dll+0xc9a0`, fault just above `RSP`).
3. **`square/certstrap` `v1.4.1` `sign` permission check:** `init` and `request-cert` succeeded end-to-end, while `sign` reported `found -rw-rw-rw-` even after `chmod 0444` because the emulated Windows file-attribute stat path does not yet reflect POSIX read-only bits as `FILE_ATTRIBUTE_READONLY`.
4. **`peco/peco` `v0.6.0` `argv[0]` flag parsing:** `go-flags` on Windows treats leading `/` in `argv[0]` as a flag prefix when `al-run --exec` forwards a raw Linux path.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch46/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `raddbg.exe` | 5,567,648 | `6367ba3d4055561b4cb5679efa607cf6b10e3734b29bf589ef980a12e2f41308` | MIT |
| `WinObjEx64_2.1.2.zip` | 405,284 | `aa6a993ac96cd8403c8597c310bd1467d36f51fcf35271716b2b55c1be4661c1` | BSD-2-Clause |
| `neko-2.4.1-win64.zip` | 3,868,460 | `3902933da42320e8bc04dbee07959ee9ff09a7848e9af48072396400cc3618c9` | MIT |
| `blocky_v0.39.0_Windows_x86_64.zip` | 16,047,906 | `67e076f40f3734d96320c1f2f80c88a555b46276aff4c7e9e37b3761bb2453e9` | Apache-2.0 |
| `peco_0.6.0_windows_amd64.zip` | 2,016,471 | `5bd9aa4bc02338a6ec8ab1ef212c7b2e54c23e2416254c7681f03e9fa6857863` | MIT |
| `grpcui_1.5.4_windows_x86_64.zip` | 10,742,880 | `24defc5a97266759239f0672090540a6b6963fce5f21ec450f27d165dc652ab8` | MIT |
| `kube-linter.exe` | 50,684,928 | `8b0ccf51f18ab786fdcdede55046afc701a75c75122e046a2f0d3244bc91274a` | Apache-2.0 |
| `gogs_v0.14.4_windows_amd64.zip` | 41,756,052 | `8018036e35f8a46d441d7cf3fce8f3d37470b4ea0d96871172e519946d7a287a` | MIT |
| `popeye_windows_amd64.tar.gz` | 20,863,743 | `fa5c155d65313e93985bdb7ed1a79fb0e310b7868848dfaf381ea081f349dacc` | Apache-2.0 |
| `certstrap-windows-amd64.exe` | 10,111,488 | `1cc5e68cfa638c19c9370550d95c06ec198fd4016dd9975448a37d3425ce01d7` | Apache-2.0 |
| `ghostunnel-windows-amd64.exe` | 65,433,774 | `9f4c502632638f473d74e73372c26e707a97b236f5d8bf0ad2637657ff896c26` | Apache-2.0 |
| `v2ray-windows-64.zip` | 19,363,950 | `46ee170d031ea3be79cc583e61e6335a612e4c87925deed2a7179b0a5fb79f60` | MIT |

### Key Extracted Binaries, Support DLLs, and Verified Generated Artifacts

- `winobjex64/WinObjEx64.exe` (`818,688` B): `6f194e8ca72d1ae8a8748a2d633a3033edafc0397b63d39cf0904ffd01d55e6c`
- `blocky/blocky.exe` (`45,399,040` B): `f9ff6001f23b78c0a9a1ea72d764ec67d6f248fbf3385e7613b0abdb5362f023`
- `gogs/gogs/gogs.exe` (`93,195,776` B): `335e345875ab8eba3a139bf435f3965c69f79c1bdc843fc23aa86eebefc6985d`
- `grpcui/grpcui.exe` (`33,355,264` B): `de68eb1a69f18620a7cbd93325d4cd488ae2cdd45c944677d419d3cb5fd28ac2`
- `peco/peco.exe` (`4,980,224` B): `aa0bce6713d9b11d54f10013e7038c1ee27150c6e569a6b39e351c68cf112786`
- `popeye/popeye.exe` (`70,377,984` B): `e7727b0e8a03c84df070e19e0b79d14d5e46ecb61fa06ffcf91ec4250964456c`
- `v2ray/v2ray.exe` (`39,981,056` B): `e7a78aa95f164569658e8d1affb566c510be119e643b71cfab45be12de649cec`
- `neko/neko-2.4.1-win64/neko.exe` (`45,568` B): `e9d9962024cb55278e21e476243fe43fe9fb0841822cac7d885688b867a547a2`
- `neko/neko-2.4.1-win64/nekoc.exe` (`241,664` B): `8277135c71b7184db8dd772ff52fbfaf0c0cc76235a3c8fccd93bcc67d8f943e`
- `neko/neko-2.4.1-win64/nekoml.exe` (`369,664` B): `1bf235bee24d2782902ffb0184a5a8bd7b92004d7737153ecf90c3ac576a4ac7`
- `neko/neko-2.4.1-win64/nekotools.exe` (`117,760` B): `977a179d4dd0993ed6e6f38f1c89099a2964a73633b0d63fed83a7489d3db0bd`
- `neko/neko-2.4.1-win64/neko.dll` (`131,072` B): `d7f57e6fe1316dae1d98d171743177795d5bfc2f5a64a710e2699aca2fdf6fa5`
- `neko/neko-2.4.1-win64/gcmt-dll.dll` (`173,056` B): `1768a7ea2abd4dd56d2d2abf762a14493b6204c5655e008bb0ce67f9760d859b`
- `work/certstrap_e2e/AnotherLayerBatch46CA.crl` (`958` B): `b9d300524ff55fb597805e70e884cfaadd7d3d0514976bf91332827938e35a97`
- `work/certstrap_e2e/AnotherLayerBatch46CA.crt` (`1,793` B): `7e4733847900c27b3ce48ecf38f6f2425801807f4dfdba48fced9178d784844a`
- `work/certstrap_e2e/AnotherLayerBatch46CA.key` (`3,311` B): `c50f5e39fbafeb2a43a185329f4cb2d29a6cab08c78b6b2cff73fd7aad092d29`
- `work/certstrap_e2e/node1.local.csr` (`895` B): `148bfa7eb2e9f138b8200d6405c40d5c54da9e1aca12ed152e1be734c0cf7b85`
- `work/certstrap_e2e/node1.local.key` (`1,743` B): `0dffac5ea871e1c5bc4e753802878e8f920d53efabde114d784a4826b31fc9be`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `58.52s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch46`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2177` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch46` removed inside WSL and verified absent (`CLEANUP_OK`).
