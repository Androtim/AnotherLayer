# Entry #934: M12 Batch 53 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry934-m12-batch53`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **84 new documented Win64 OS/CRT/NT exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch53.rs` (zero duplicates with earlier batches, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `user32.dll`, `kernel32.dll`, `dbghelp.dll`, and `ntdll.dll`).

It live-verifies **9 strictly permissive** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-52, unpacked strictly inside `/tmp/al_batch53/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning Google/VMware's C/C++ DynamoRIO dynamic binary instrumentation suite, Unicode's MSVC2026 C/C++ ICU4C 79.1 suite (all 17 `.exe` binaries and 6 `.dll` libraries), Agda 2.9.0, Roc 0.1.0, Kubescape, vCluster, Woodpecker CI (agent + CLI), Prometheus `json_exporter`, and `tbls` (Go + CGO SQLite 3.54.1). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `DynamoRIO/dynamorio` `cronbuild-11.92.20811` (`BSD-3-Clause`, Google/VMware C/C++ Win32 suite):
   - **Unlocked `closewnd.exe`** from 1 unresolved import (`USER32.dll!SendMessageTimeoutA`) to `79/79` (`unresolved=0`, `hle_errors=0`, `exit_code=1` usage, `ExitProcess`, `25.82ms`).
   - **Unlocked `winsyms.exe`** from 3 unresolved imports (`dbghelp.dll!SymEnumSymbols`, `SymFromName`, `SymSearch`) to `92/92` (`unresolved=0`, `hle_errors=0`, `exit_code=1` usage, `ExitProcess`, `26.04ms`).
   - **Unlocked `drinjectlib.dll` (`ntdll.dll!strrchr`, `Nt*`, `LdrGetDllHandle`, `Ki*`, `RtlQueryEnvironmentVariable_U`, `DebugSetProcessKillOnExit`) and `dynamorio.dll` (75 `ntdll.dll` CRT/RTL/NT exports)** across:
     - `drrun.exe -version`: printed `drrun version 11.92.20811 -- build 0` (`hle_errors=0`, `exit_code=0`, `ExitProcess`, `37.64ms`); `-help` printed full usage manual (`exit_code=0`, `37.69ms`).
     - `drinject.exe -help`: printed full usage manual (`hle_errors=0`, `exit_code=0`, `ExitProcess`, `37.01ms`).
     - `drltrace.exe -version`: printed `drltrace version 2.6.20799 -- build 0` (`hle_errors=0`, `exit_code=0`, `ExitProcess`, `63.45ms`).
     - `symquery.exe -help`: printed full usage manual (`hle_errors=0`, `exit_code=1` usage, `ExitProcess`, `50.65ms`).
     - `drcov2lcov.exe -help`: printed full usage manual (`hle_errors=0`, `exit_code=1` usage, `ExitProcess`, `52.10ms`).
     - `drraw2trace.exe -help`: printed full usage manual (`hle_errors=0`, `exit_code=1` usage, `ExitProcess`, `55.74ms`).
   - **Real x86-64 disassembly:** `drdisas.exe -mode x64 48 89 e5 90 c3` printed `mov rbp, rsp` / `nop` / `ret` (`89/89`, `unresolved=0`, `354` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `33.36ms`).
   - `drconfig.exe -version`: printed `drconfig version 11.92.20811 -- build 0` (`119` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `30.77ms`).
   - `DRcontrol.exe -help`, `DRkill.exe -help`, and `DRview.exe -help`: each printed full usage output (`unresolved=0` at runtime, `hle_errors=0`, `exit_code=1` usage, `28-41ms`).
2. `unicode-org/icu` `release-79.1` (`Unicode-3.0`, MSVC2026 C/C++ suite; 17 `.exe` targets and 6 `.dll` libraries; zero OS/CRT/MSVC unresolved imports across all 23 binaries):
   - `icuinfo.exe` (and `-v`): printed full XML system report (`version=79.1`, `version.unicode=18.0`, `cldr.version=49.0`, `tz.version=2026e`, `ICU Initialization returned: U_ZERO_ERROR`, `312` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `243.04ms`).
   - **Real encoding conversion and transliteration (`uconv.exe`):**
     - `--list`: listed all 230+ encoding aliases (`5,004` HLE calls, `hle_errors=0`, `exit_code=0`).
     - `-f UTF-8 -t UTF-16LE` and back `-f UTF-16LE -t UTF-8`: exact byte-for-byte round-trip of `'Héllo wörld! naïve café résumé 日本語\n'` (`47` B -> `70` B -> `47` B, `exit_code=0`, `hle_errors=0`).
     - `-x Latin-ASCII`: converted to `'Hello world! naive cafe resume 日本語\n'` (`41` B, `40,952` HLE calls, `hle_errors=0`, `exit_code=0`).
     - `-x Any-Upper`: converted to `'HÉLLO WÖRLD! NAÏVE CAFÉ RÉSUMÉ 日本語\n'` (`47` B, `35,164` HLE calls, `hle_errors=0`, `exit_code=0`).
   - **Real resource compilation and round-trip:**
     - `genrb.exe -d work work/en_test.txt`: compiled `en_test.txt` (`85` B) into `en_test.res` (`140` B, `135` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`).
     - `derb.exe -s work -c en_test`: decompiled `en_test.res` back to `en_test{ count:int { 42 } greeting { "Hello AnotherLayer!" } }` (`190` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `189.44ms`).
     - `genccode.exe -d work work/sample.bin`: generated `sample_bin.c` (`343` B, `16` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`).
     - `gencmn.exe -n demo -d work -s work 0 work/pkg.lst`: packed `en_test.res` into `demo.dat` (`20` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `160.19ms`).
     - `icupkg.exe -l work/demo.dat`: listed `en_test.res` (`exit_code=2` noting missing parent `en.res`, `hle_errors=0`, `163.69ms`).
   - Remaining ICU tools (`genbrk.exe`, `gencfu.exe`, `gencnval.exe`, `gendict.exe`, `gennorm2.exe`, `gensprep.exe`, `icuexportdata.exe`, `makeconv.exe`, `pkgdata.exe`, `icutest79.exe`) all loaded with zero OS/CRT unresolved imports and executed `--help` cleanly (`hle_errors=0`).
3. `agda/agda` `v2.9.0` (MIT-style permissive, GHC/Haskell theorem prover):
   - `agda.exe --version`: printed `Agda version 2.9.0` (`396/396`, `unresolved=0`, `739,132` relocs, `2` TLS callbacks, `1,551` SEH entries, `477` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `677.87ms`).
4. `roc-lang/roc` `0.1.0` (`UPL-1.0`, Roc compiler, `294,859,264` B):
   - `roc.exe version`: printed `Roc compiler version 0.1.0` (`363/363`, `unresolved=0`, `167,764` relocs, `3` TLS callbacks, `149,135` SEH entries, `4,655` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `3,397.68ms`).
5. `k1LoW/tbls` `v1.98.0` (`MIT`, Go + CGO SQLite 3.54.1):
   - `tbls.exe version`: printed `1.98.0` (`154/154`, `unresolved=0`, `523,952` relocs, `2` TLS callbacks, `94,693` SEH entries, `3,306` HLE calls, `dyn_load=15`, `dyn_proc=48`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,798.83ms`).
   - **Real SQLite schema inspection:** `tbls.exe out --dsn sqlite:///tmp/al_batch53/work/demo.db` opened SQLite 3.54.1 via CGO and printed the full JSON schema including columns, primary keys, unique index, and foreign key relation (`6,984` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,224.82ms`).
6. `kubescape/kubescape` `v4.0.23` (`Apache-2.0`, Go, `316,043,264` B):
   - `kubescape.exe version`: printed `Your current version is: v4.0.23` (`50/50`, `unresolved=0`, `905,654` relocs, `191,108` SEH entries, `4,858` HLE calls, `dyn_load=17`, `dyn_proc=46`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `2,514.11ms`).
   - `kubescape.exe list controls`: ran cleanly offline (`4,637` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`).
7. `loft-sh/vcluster` `v0.38.1` (`Apache-2.0`, Go, `106,054,144` B):
   - `vcluster-windows-amd64.exe --version`: printed `vcluster version 0.38.1` (`50/50`, `unresolved=0`, `403,932` relocs, `108,743` SEH entries, `4,351` HLE calls, `dyn_load=11`, `dyn_proc=37`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,189.46ms`).
   - `--help`: printed full command reference (`3,996` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`).
8. `woodpecker-ci/woodpecker` `v3.21.0` (`Apache-2.0`, Go agent + CLI):
   - `woodpecker-agent.exe --version`: printed `woodpecker-agent version 3.21.0` (`48/48`, `unresolved=0`, `258,790` relocs, `69,281` SEH entries, `1,475` HLE calls, `dyn_load=9`, `dyn_proc=30`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `625.39ms`).
   - `woodpecker-cli.exe --version`: printed `woodpecker-cli version 3.21.0` (`48/48`, `unresolved=0`, `313,752` relocs, `80,791` SEH entries, `1,208` HLE calls, `dyn_load=15`, `dyn_proc=45`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `783.72ms`).
   - **Real YAML pipeline linting:** `woodpecker-cli.exe lint wp.yml` printed `Config is valid` (`1,380` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`).
9. `prometheus-community/json_exporter` `v0.8.0` (`Apache-2.0`, Go):
   - `json_exporter.exe --version`: printed `json_exporter, version 0.8.0` (`go1.26.5`, `windows/amd64`, `48/48`, `unresolved=0`, `64,768` relocs, `13,949` SEH entries, `636` HLE calls, `dyn_load=8`, `dyn_proc=22`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `182.07ms`).
   - **Real config check:** `json_exporter.exe --config.check --config.file=je.yml` parsed and validated the YAML configuration (`564` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `138.12ms`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch53.rs`)

Implemented **84 unique documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`user32.dll` (1):** `SendMessageTimeoutA` (writes `0` to `lpdwResult` if valid, returns `0` for null `hwnd`, `1` otherwise without dispatching to host windows).
- **`kernel32.dll` (1):** `DebugSetProcessKillOnExit` (tracks flag in an `AtomicBool`, returns `TRUE`).
- **`dbghelp.dll` (7):** `SymEnumSymbols`, `SymFromName`, `SymSearch`, `SymEnumLines`, `SymGetTypeFromName`, `SymGetTypeInfo`, `SymLoadModuleExW`.
- **`ntdll.dll` (75):**
  - 21 real CRT string/character/conversion helpers (`strchr`, `strrchr`, `strcmp`, `strncmp`, `_strcmpi`, `_stricmp`, `_strnicmp`, `strncpy`, `strncat`, `strstr`, `wcschr`, `wcscmp`, `wcsncmp`, `_wcsicmp`, `wcsncpy`, `wcsncat`, `wcsstr`, `atoi`, `strtoul`, `tolower`, `iswctype`).
  - 9 RTL helpers (`RtlFreeAnsiString`, `RtlFreeOemString`, `RtlQueryEnvironmentVariable_U`, `RtlCreateHeap`, `RtlDestroyHeap`, `RtlLockHeap`, `RtlUnlockHeap`, `RtlValidateHeap`, `RtlConvertSidToUnicodeString`).
  - 2 real clock/counter syscalls (`NtQuerySystemTime` returning current UTC FILETIME in 100-ns ticks, `NtQueryPerformanceCounter` returning monotonic `Instant` ticks at `10_000_000` Hz).
  - 43 sandboxed NT kernel/process/dispatcher boundary exports (`LdrGetDllHandle`, `KiRaiseUserExceptionDispatcher`, `KiUserApcDispatcher`, `KiUserCallbackDispatcher`, `KiUserExceptionDispatcher`, `NtTestAlert`, `NtSetIntervalProfile`, `NtContinue`, `NtCallbackReturn`, `NtCreateThread`, `NtCreateIoCompletion`, `NtCreateProfile`, `NtStartProfile`, `NtStopProfile`, `NtQueryIntervalProfile`, `NtGetContextThread`, `NtSetContextThread`, `NtSetInformationThread`, `NtSuspendThread`, `NtTerminateThread`, `NtQueryVirtualMemory`, `NtReadVirtualMemory`, `NtWriteVirtualMemory`, `NtFlushVirtualMemory`, `NtSetValueKey`, `NtQuerySecurityObject`, `NtCreateDirectoryObject`, `NtOpenKey`, `NtCreateKey`, `NtOpenDirectoryObject`, `NtOpenSymbolicLinkObject`, `NtQuerySymbolicLinkObject`, `NtOpenSection`, `NtQueryFullAttributesFile`, `NtEnumerateKey`, `NtEnumerateValueKey`, `NtOpenProcessToken`, `NtOpenThreadToken`, `NtQueryInformationToken`, `NtCreateEvent`, `NtSetEvent`, `NtClearEvent`, `NtCancelIoFile`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`DynamoRIO` `drmemory.exe` and `tracedump.exe`:** Both now load `dynamorio.dll` with zero OS import errors and execute before hitting `EXCEPTION_ACCESS_VIOLATION` (`read at 0x122`) inside `dynamorio.dll` (`+0xb4fbb` and `+0xadfab`, respectively). Investigating the uninitialized offset inside `dynamorio.dll` standalone init should unlock both tools fully.
2. **`DynamoRIO` `drstrace.exe` and `drmemtrace_launcher.exe`:** `drstrace.exe` imports `isdigit` and `strtol` from `dynamorio.dll`, and `drmemtrace_launcher.exe` imports `sqrt` from `dynamorio.dll`, which are not exported by the bundled `dynamorio.dll` build inspected during this run.
3. **`DynamoRIO` `DRstats.exe` (GUI):** Surfaces 76 unresolved imports across `GDI32.dll`, `MSIMG32.dll`, `gdiplus.dll`, and `OLEACC.dll` (`CopyMetaFileW`, `CreateEllipticRgn`, `CreateHatchBrush`, `Escape`, `ExtFloodFill`, `FrameRgn`, `GetBoundsRect`, `GetCurrentPositionEx`, etc.).

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch53/` in WSL and were deleted completely after verification (`CLEANUP_OK: True`, never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `DynamoRIO-Windows-11.92.20811.zip` | 473,344,524 | `f98be1063031ce6cd5d4d6b601bae6a6c979b93260513b007f9a12bac6a0e47b` | BSD-3-Clause |
| `icu4c-79.1-Win64-MSVC2026.zip` | 31,399,009 | `c4ae1cbadb4187007f76f8b1bcf3a10deb699395ab3c74df01362bfdfa0f1ac2` | Unicode-3.0 |
| `Agda-v2.9.0-win64.zip` | 22,129,167 | `092438d549fb5e903ed35d94c81f2355fa469f5a994b1e3a2fa655d3b7593f0d` | MIT-style |
| `roc-windows_x86_64-0.1.0.zip` | 92,938,776 | `32ec57fc3a22303877043b6e0a8a45d10700624abb8ff3ddee180cb176d259ae` | UPL-1.0 |
| `kubescape_4.0.23_windows_amd64.tar.gz` | 133,946,410 | `65e21cde17e2c7a6e8a7a9ca6e670e8eb885e59afc08108e99bbcaed12b11711` | Apache-2.0 |
| `vcluster-windows-amd64.exe` | 106,054,144 | `49e32f4816cdcbfbf66de026368b36cc7179ae958ee1dcf9d6036403b5fed99a` | Apache-2.0 |
| `woodpecker-agent_windows_amd64.zip` | 16,895,264 | `e44e25812ce0ba6559bcb7ddd70ccced30b7d5f95d388ede0c2c037da12b7885` | Apache-2.0 |
| `woodpecker-cli_windows_amd64.zip` | 21,762,515 | `a5db3caf796c2a9e9f7f40acc94e2f8697f2aae75019e7a28b6de777a18bca6d` | Apache-2.0 |
| `json_exporter-0.8.0.windows-amd64.tar.gz` | 10,620,415 | `f0e3e37fa3dccbf936ff8c305fb9017c1d5e98c561869b325b9a18434cb5cdb1` | Apache-2.0 |
| `tbls_v1.98.0_windows_amd64.zip` | 32,152,101 | `e4f392e6764c331dfc0af9dbc8d11c3bccd3f91d6dcdadab423d4b5f55bca64d` | MIT |

### Extracted Key PE64 Binaries

- `icu/bin64/icuinfo.exe` (`16,896` B): `991438184be95df8be7444f33f58ffb3f79a9d4f068edd3ffe4fcbf6c5144f64`
- `icu/bin64/uconv.exe` (`57,856` B): `22ee7ccd58eb265009478560f0858c72f5735c8f733837571d0761d5daf3c6b4`
- `icu/bin64/genrb.exe` (`485,888` B): `bb994fc87821393c8ea17fb797ea381d105d0ac0153e695683004e14ca617447`
- `icu/bin64/derb.exe` (`27,648` B): `66f849dea7f507706152ec1643bf7ad9363d7a2b7f7c29455703e5ede051d105`
- `icu/bin64/genccode.exe` (`16,384` B): `93504676f6e16d917acff53d5d3c5968f34d8a631df01a6126406f352f087b1d`
- `icu/bin64/gencmn.exe` (`16,384` B): `15633279a120a4f7a0f7b3b2d89bb6d589257582cee0c7e9ca5be1cb7d1682ff`
- `icu/bin64/icupkg.exe` (`28,160` B): `737fe38cff05c554805643f741339b3491ea3304d640e5241d761503093271f5`
- `icu/bin64/icuuc79.dll` (`2,884,096` B): `5898b5127216ffd9d6d7178ee85d1727f9e27fc9c328d7a8ce5c19edb1723cea`
- `icu/bin64/icuin79.dll` (`3,868,672` B): `1c8a2a9f165b8d41c28c7f9dce13e6660278bf7a9b69b396f33fed3d14236cd4`
- `icu/bin64/icudt79.dll` (`33,561,088` B): `cc0deac833891bb1e52e5d8c24707e9a904d61ab7342542b8c951924bf4d64c8`
- `agda/agda.exe` (`94,282,752` B): `fc11823a5ef5af5f8d1c7738e679e1abdcc134dd7fed65cefca2710a5bb5706e`
- `roc/roc-windows_x86_64-0.1.0/roc.exe` (`294,859,264` B): `fdc0d8f1bcbbb618fcb6e861fa37943b17762d413a8d449d03e2c6cd5c377f64`
- `kubescape/kubescape.exe` (`316,043,264` B): `2abecddfe9b8ad46362a2e8e7509ef32289205f8919f19a932d12bf6ff505e36`
- `vcluster/vcluster-windows-amd64.exe` (`106,054,144` B): `49e32f4816cdcbfbf66de026368b36cc7179ae958ee1dcf9d6036403b5fed99a`
- `woodpecker_agent/woodpecker-agent.exe` (`62,765,568` B): `6b1b9f1cacbd0987ed8e4984ae2aafc2de367c80cc04f727e830ed94555c2120`
- `woodpecker_cli/woodpecker-cli.exe` (`77,819,392` B): `353c0a2007220b096b95ca0f804c590b3d607d0b7d260f42e134a6f4e191b026`
- `json_exporter/json_exporter-0.8.0.windows-amd64/json_exporter.exe` (`20,747,776` B): `f24590fd62e456fa57f5da23f89373dd5f46c073a673cca4fe790e47925fb57c`
- `tbls/tbls.exe` (`101,918,720` B): `6d4af3748402fbf7533f01118a6e0e162b85ce55182be9098ef7c395d8bfcf81`
- `dynamorio/.../bin64/drdisas.exe` (`957,952` B): `c96811f2e9b7ddb2902365ed9e2167fe14d48a5daff3294cb5bba05626a1071f`
- `dynamorio/.../bin64/drconfig.exe` (`282,112` B): `cca16ba2d72d9e936a8e5e6dd036cc8eda3a51a9fa39e98d6ad82aa840e483fa`
- `dynamorio/.../bin64/drrun.exe` (`282,112` B): `5dab6d9183be5529ab63042bc70f17133225ce2d450554928b0dc655f42543e3`
- `dynamorio/.../bin64/drinject.exe` (`265,728` B): `4929ab1cdccc1febad3fe7d3632aee8a49148def11446fd162aec6d011010889`
- `dynamorio/.../bin64/closewnd.exe` (`144,384` B): `35b424383a4cdbf53ef4fbbd0af5245839b526b9b7aff80dd62c707fa53f5a11`
- `dynamorio/.../bin64/DRcontrol.exe` (`311,296` B): `073870ebe61a3bde63c7390430507d2df70404c86e78bf6ceac5d14dbfa4348e`
- `dynamorio/.../bin64/DRkill.exe` (`228,864` B): `3fa0533c8f7a68b135041699cec2ab2de4fc6409afed6a1942a1d5b1beb5d75a`
- `dynamorio/.../bin64/DRview.exe` (`268,288` B): `a54551ae7b756b1734c5d242cb8909557650fb79a6ad2e82aee4dc9ee718e0c5`
- `dynamorio/.../bin64/drinjectlib.dll` (`793,088` B): `bfaa2114ca183bdbb028734af011bb104a6eef4404934cb0e6209b6aa35e9fa2`
- `dynamorio/.../drmemory/bin64/winsyms.exe` (`175,616` B): `5f8affa9ff82c08eb03a2acb9907b76271bd2e7e1615004fc99af1b96351dc70`
- `dynamorio/.../drmemory/bin64/symquery.exe` (`346,624` B): `ea638a0f8ae381635fe47a0c62e43dc90350850bea1b5a7125948da00a17e0d6`
- `dynamorio/.../drmemory/bin64/drltrace.exe` (`1,207,808` B): `59875f5f35ca8a553ea70fc1e603c68cd824c1a764d48b216f98948223e5293a`
- `dynamorio/.../drmemory/bin64/drmemory.exe` (`1,291,264` B): `d40c5fa769d82d673fe3df3b91649b703bf69c8fc8a4e715d455e9cf1e4da2b4`
- `dynamorio/.../drmemory/bin64/dynamorio.dll` (`1,723,904` B): `3fc6e833c29e6ebbae0a1620960f87db3d5159f43a9996502ce18f4b9c142fde`
- `dynamorio/.../tools/bin64/drcov2lcov.exe` (`573,440` B): `c5b574be6d34900da565bf9ae2634f863295401a722869de66e9340bb1757de4`
- `dynamorio/.../tools/bin64/drraw2trace.exe` (`1,246,720` B): `c6e905b75f5f116945696a76b9dea7c7822d107e692da9e7e90f3a0522504d98`
- `dynamorio/.../samples/bin64/tracedump.exe` (`157,696` B): `72c90e6f5af69a35a2ac5169a900e5730dbe14d08a08bdcea548dd20a575a736`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`FMT_PASS`, `0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`CLIPPY_PASS`, `0` warnings; `28.46s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch53`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`11.99s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2276` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch53` removed inside WSL and verified absent (`CLEANUP_OK: True`).
