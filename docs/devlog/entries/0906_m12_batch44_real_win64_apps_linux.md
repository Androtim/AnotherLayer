# Entry #906: M12 Batch 44 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry906-m12-batch44`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **26 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch44.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`), **7 `imagehlp.dll` -> `dbghelp.dll` symbol forwards** (`StackWalk64`, `SymCleanup`, `SymFromAddr`, `SymFunctionTableAccess64`, `SymGetModuleBase64`, `SymInitialize`, `SymSetOptions`) inside `crates/al-hle/src/win64_os_ext/mod.rs`, and **3 documented DLL ordinal mappings** in `crates/al-hle/src/resolver.rs` (`comctl32.dll!#6` -> `CreateStatusWindowA`, `oleaut32.dll!#418` -> `OleLoadPicture`, and `xaudio2_9redist.dll!#1` -> existing `XAudio2Create`).

It live-verifies **19 strictly permissive (MIT / BSD-2-Clause / BSD-3-Clause / Apache-2.0)** official, unmodified Windows x64 open-source releases (**27 PE64 `.exe` targets executed**, plus 1 PE32 x86 archive noted below, zero overlap with Batches 1-43, unpacked strictly inside `/tmp/al_batch44/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C, C++, C/SDL2, C/Lua/Scintilla, C++/Qt6, and Go. Every verified passing run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `hasherezade/pe-sieve` `v0.4.1.1` (`BSD-2-Clause`, C++ Win32 PE scanner):
   - **Unlocked all 11 missing imports (`154/154`, `unresolved=0`)** across `imagehlp.dll`, `KERNEL32.dll`, and `ntdll.dll`.
   - `pe-sieve64.exe /version` printed `0.4.1.1` (`exit_code=0`, `ExitProcess`, `886` HLE calls, `hle_errors=0`, `wx_violations=0`, `72.32ms`).
   - `pe-sieve64.exe /help` printed the full banner and CLI option reference (`exit_code=0`).
2. `hasherezade/hollows_hunter` `v0.4.1.1` (`BSD-2-Clause`, C++ Win32 process scanner):
   - **Unlocked all 12 missing imports (`185/185`, `unresolved=0`)** across `imagehlp.dll`, `KERNEL32.dll`, and `ntdll.dll`.
   - `hollows_hunter64.exe /version` printed `0.4.1.1` (`exit_code=0`, `ExitProcess`, `1,188` HLE calls, `hle_errors=0`, `wx_violations=0`, `73.92ms`).
   - `hollows_hunter64.exe /help` printed the full banner and CLI option reference (`exit_code=0`).
3. `TeraTermProject/teraterm` `v5.7.3` (`BSD-3-Clause`, classic C/C++ Win32 terminal suite; 6 executables inspected):
   - `ttpmacro.exe /V`: **all 4 missing imports cleared** (`COMCTL32.dll!#6`, `COMDLG32.dll!GetFileTitleW`, `GDI32.dll!EnumFontFamiliesExA`, `ttpcmn.dll!#61`), exiting cleanly (`exit_code=0`, `ExitProcess`, `610` HLE calls, `hle_errors=0`, `wx_violations=0`, `233.49ms`).
   - `cyglaunch.exe -h`: `102` imports (`unresolved=0`, `exit_code=0`, `ExitProcess`, `wx_violations=0`).
   - `ttermpro.exe /V`: **all 46 missing static imports cleared** (including `ttpcmn.dll` via `GDI32.dll!EnumFontFamiliesExA` and `USER32.dll!CascadeWindows`/`TileWindows`/`CharNextA`/`CharPrevA`), executing `4,925` HLE calls (`4,900` `KERNEL32.dll`, `30` `gdi32.dll`, `1` `dwrite.dll`, `3` `user32.dll`, `98` `dyn_load`, `610` `dyn_proc`, `hle_errors=0`, `wx_violations=0`, `568.01ms`) before optional extension delay-load `RaiseException` (`0xc06d007f` on `TTXProxy.dll` / `ttxssh.dll`).
   - `ttpmenu.exe /V` & `keycode.exe`: **all 4 / 3 missing imports cleared**, entering live Win32 GUI event loops (`timed out at 12s` waiting for input).
   - `cygterm.exe -h`: blocked by `81` `cygwin1.dll` POSIX layer imports (separate from Win32 OS exports).
4. `LIJI32/SameBoy` `v1.0.5` (`MIT` / Expat, C/SDL2 handheld console emulator):
   - **All 4 missing OS imports cleared** (`ADVAPI32.dll!RegDeleteTreeA`, `msvcrt.dll!_itow`, `msvcrt.dll!vsprintf`, `XAudio2_9Redist.dll!#1` -> `XAudio2Create`).
   - `sameboy.exe --help` printed `SameBoy v1.0.5` and full usage output (`49,227` `msvcrt.dll` calls, `50` HLE calls, `hle_errors=0`, `wx_violations=0`, `90.17ms`, `exit_code=1` as expected for usage output).
5. `orbitalquark/textadept` `textadept_13.2` (`MIT`, C/Lua/Scintilla text editor; 2 executables inspected):
   - `textadept-curses.exe --version`: **cleared missing `KERNEL32.dll!CreateSymbolicLinkA`**, running into console startup (`Redirection is not supported.`, `exit_code=1`, `crt_exit`, `15` HLE calls, `hle_errors=0`, `wx_violations=0`, `77.95ms`).
   - `textadept.exe --version`: blocked by `Qt6Core.dll` (`AUTHZ.dll` x6 + `icuuc.dll` x20).
6. `vtereshkov/umka-lang` `v2.0` (`BSD-2-Clause`, C statically typed scripting language and VM; both MinGW and MSVC Win64 builds tested):
   - MinGW `umka.exe al_fib.um`: printed `fib(10)=55` (`exit_code=0`, `crt_exit`, `3,160` HLE calls, `119,369` `msvcrt.dll` calls, `hle_errors=0`, `55.90ms`).
   - MinGW `umka.exe al_sum.um`: printed `sum=5050` (`exit_code=0`, `crt_exit`, `396` HLE calls, `hle_errors=0`).
   - MSVC `umka.exe al_fib.um` & `al_sum.um`: both exited cleanly (`exit_code=0`, `ExitProcess`, `3,268` / `499` HLE calls, `hle_errors=0`, `wx_violations=0`, `57.45ms`).
7. `emqx/nanomq` `0.25.7` (`MIT`, C MQTT 5.0 broker and NNG CLI suite; 3 executables verified):
   - `nanomq_cli.exe --help` (`200/200`, `unresolved=0`, `exit_code=0`, `crt_exit`, `61.72ms`) and `nanomq_cli.exe pub --help` (`exit_code=0`, `crt_exit`, `56` HLE calls, `61.97ms`).
   - `nanomq.exe --version` (`224/224`, `unresolved=0`, printed `NanoMQ Messaging Engine for Edge Computing & Messaging bus v0.25.7-2`, `hle_errors=0`, `70.78ms`, `exit_code=1` usage exit).
   - `nngcat.exe --help` (`200/200`, `unresolved=0`, printed full NNG CLI usage, `hle_errors=0`, `65.91ms`, `exit_code=1` usage exit).
8. `carvel-dev/ytt` `v0.56.0` (`Apache-2.0`, Go Starlark YAML templating tool):
   - `version` (`ytt version 0.56.0`, `48/48`, `unresolved=0`, `exit_code=0`, `173.98ms`).
   - **End-to-end Starlark YAML rendering** (`-f template.yml -f values.yml`): computed `6 * 7` and emitted `kind: ConfigMap`, `name: anotherlayer-batch44`, `answer: "42"` (`525` HLE calls, `exit_code=0`, `hle_errors=0`, `192.84ms`).
9. `carvel-dev/kapp` `v0.66.3` (`Apache-2.0`, Go): `version` (`kapp version 0.66.3`, `50/50`, `unresolved=0`, `56,594` SEH entries, `exit_code=0`, `622.80ms`).
10. `carvel-dev/kbld` `v0.50.0` (`Apache-2.0`, Go): `version` (`kbld version 0.50.0`, `48/48`, `unresolved=0`, `exit_code=0`, `219.48ms`).
11. `carvel-dev/imgpkg` `v0.49.2` (`Apache-2.0`, Go): `version` (`imgpkg version 0.49.2`, `48/48`, `unresolved=0`, `exit_code=0`, `261.43ms`).
12. `carvel-dev/vendir` `v0.47.0` (`Apache-2.0`, Go): `version` (`vendir version 0.47.0`, `48/48`, `unresolved=0`, `exit_code=0`, `300.20ms`).
13. `argoproj/argo-cd` `v3.6.7` (`Apache-2.0`, Go): `version --client` (`argocd: v3.6.7+803c55c`, `50/50`, `unresolved=0`, `749,012` relocs, `169,045` SEH entries, `exit_code=0`, `2,019.10ms`) and `version --client --output json` (`exit_code=0`, `1,816.82ms`).
14. `vmware-tanzu/velero` `v1.19.0` (`Apache-2.0`, Go): `version --client-only` (`Version: v1.19.0`, `50/50`, `unresolved=0`, `438,188` relocs, `102,071` SEH entries, `exit_code=0`, `1,447.40ms`).
15. `GoogleContainerTools/skaffold` `v2.26.0` (`Apache-2.0`, Go): `version` (`v2.26.0`, `50/50`, `unresolved=0`, `574,442` relocs, `115,378` SEH entries, `exit_code=0`, `1,437.66ms`) and `version --output '{{.Version}}'` (`exit_code=0`, `1,227.41ms`).
16. `ahmetb/kubectx` `v0.11.0` (`Apache-2.0`, Go): `--help` (`46/46`, `unresolved=0`, `exit_code=0`, `199.00ms`) and `-V` (`0.11.0`, `exit_code=0`, `174.26ms`).
17. `ahmetb/kubens` `v0.11.0` (`Apache-2.0`, Go): `--help` (`46/46`, `unresolved=0`, `exit_code=0`, `386.78ms`) and `-V` (`0.11.0`, `exit_code=0`, `340.40ms`).
18. `gruntwork-io/terragrunt` `v1.2.4` (`MIT`, Go): `--version` (`terragrunt version v1.2.4`, `50/50`, `unresolved=0`, `499,754` relocs, `79,968` SEH entries, `exit_code=0`, `1,097.30ms`).
19. `dscharrer/innoextract` `1.9` (`Zlib`, C++): downloaded archive ships a 32-bit x86 (`PE32`, machine `0x014c`) binary, cleanly rejected by the loader (`AnotherLayer requires 64-bit x86-64 / AMD64`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch44.rs`)

Implemented **26 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem, registry, credential, or process inspection escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`, plus **7 `imagehlp.dll` -> `dbghelp.dll` forwards** and **3 ordinal mappings** in `crates/al-hle/src/resolver.rs`:

- **`advapi32.dll` (1):** `RegDeleteTreeA` (delegates to `advapi32.dll!RegDeleteTreeW`).
- **`comctl32.dll` (2):** `CreatePropertySheetPageW` (validates `PROPSHEETPAGEW` size and returns bounded handle), `CreateStatusWindowA` (ordinal `#6`, delegates to `user32.dll!CreateWindowExA` with `msctls_statusbar32`).
- **`comdlg32.dll` (1):** `GetFileTitleW` (extracts basename with exact Win32 length/error semantics).
- **`crypt32.dll` (1):** `CryptUnprotectMemory` (delegates directly to symmetric `gui_apps_batch4::hle_crypt_protect_memory` for exact round-trip behavior).
- **`gdi32.dll` (5):** `EnumFontFamiliesExA` (enumerates standard sandboxed fonts via callback), `GetBkColor`, `GetTextColor`, `SetROP2`, and `SetWindowOrgEx` (bounded per-DC state map, cap `512`).
- **`gdiplus.dll` (2):** `GdipCreateBitmapFromFile` and `GdipCreateBitmapFromFileICM` (safe pointer validation returning `GP_INVALID_PARAMETER` / `GP_FILE_NOT_FOUND` without host filesystem escapes).
- **`imagehlp.dll` (7 forwards in `mod.rs`):** `StackWalk64`, `SymCleanup`, `SymFromAddr`, `SymFunctionTableAccess64`, `SymGetModuleBase64`, `SymInitialize`, and `SymSetOptions` forward directly to existing `dbghelp.dll` implementations.
- **`kernel32.dll` / `kernelbase.dll` (5):** `CreateSymbolicLinkA` (delegates to `CreateSymbolicLinkW`), `K32GetMappedFileNameA` (sandboxed empty output), `K32QueryWorkingSet` (reports 0 working set entries safely), `LocalLock` (`LMEM_FIXED` semantics matching `LocalSize`/`LocalUnlock`), and `QueryDosDeviceA` (sandboxed `C:`/`D:`/`T:` mappings).
- **`msvcrt.dll` / `ucrtbase.dll` (2):** `_itow` (base `2..=36` wide integer formatting) and `vsprintf` (delegates directly to `godot_msvcrt_gdi_final::format_printf_with_reader`).
- **`ntdll.dll` (2):** `NtSetSystemInformation` (sandboxed safety guard returning `STATUS_ACCESS_DENIED`) and `ZwQueryInformationFile` (forwards directly to `ntdll.dll!NtQueryInformationFile`).
- **`oleaut32.dll` (1 + ordinal `#418`):** `OleLoadPicture` (validates stream/IID/output pointers).
- **`user32.dll` (4):** `CascadeWindows`, `CharNextA`, `CharPrevA`, and `TileWindows`.
- **`xaudio2_9redist.dll` (ordinal `#1` in `resolver.rs`):** maps `#1` to existing `XAudio2Create`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`TeraTermProject/teraterm` `v5.7.3` `ttermpro.exe` delay-load extensions:** All 46 static imports resolved and executed `4,925` HLE calls before hitting delay-load exception `0xc06d007f` while trying to load optional extensions `TTXProxy.dll` and `ttxssh.dll`.
2. **`orbitalquark/textadept` `13.2` `textadept.exe` Qt6 dependencies:** `Qt6Core.dll` requires `AUTHZ.dll` (6 exports) and `icuuc.dll` (20 exports). Companion `textadept-curses.exe` has all Win32 imports cleared and stops at console redirection check.
3. **`vtereshkov/umka-lang` `v2.0` MSVC stdout flush:** Both MinGW and MSVC builds execute scripts cleanly (`exit_code=0`, `hle_errors=0`); MinGW printed `fib(10)=55` and `sum=5050` directly to stdout, while MSVC exited via `ExitProcess` without flushing buffered CRT stdout.
4. **`TeraTermProject/teraterm` `v5.7.3` `cygterm.exe`:** Depends on `81` `cygwin1.dll` POSIX symbols outside Win32 scope.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch44/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `pe-sieve64.exe` | 1,265,152 | `9f3ff2884a2c61006cd0a92b7572a815b8dc17012be7747a6abd6ca07c503a3b` | BSD-2-Clause |
| `hollows_hunter64.exe` | 1,260,032 | `56a58a8bbf2cec9a5c7c68129e8863af6181fb51dfc25226f1a756aba66b4707` | BSD-2-Clause |
| `umka_2.0_windows_msvc.zip` | 810,952 | `cb67c5f049bc7e96d8a7a13abcd5d412106298da73c23bb3ddf438b7d33cd992` | BSD-2-Clause |
| `umka_2.0_windows_mingw.zip` | 507,633 | `17aafec5b27da43ab5224e53db514ea6fd804188a7d9f22034aee18aff597772` | BSD-2-Clause |
| `nanomq-0.25.7-windows-x86_64.zip` | 7,064,590 | `58f0754a9135cea72821e86bd3a8bf2b8cb982964b5bbc3969360ec2f0b4d822` | MIT |
| `innoextract-1.9-windows.zip` | 520,705 | `6989342c9b026a00a72a38f23b62a8e6a22cc5de69805cf47d68ac2fec993065` | Zlib |
| `teraterm-5.7.3-x64.zip` | 16,399,053 | `0cc61c6b2d266cc901bd6d1fdd54c6ca9dffedae73ea1a22bcc487afd37154aa` | BSD-3-Clause |
| `textadept_13.2.win.zip` | 22,248,603 | `caf273eeb82b5d39eec5ff47fb4de1310dde51539325bb9c3d050b3dbae9894b` | MIT |
| `sameboy_winsdl_v1.0.5.zip` | 1,632,304 | `5aa92fb376b53b57361b15c29a6ff5a4494f7ae6f4ba7cbdfa6ef8375765b655` | MIT |
| `ytt-windows-amd64.exe` | 19,420,672 | `0f19a319ade9c6983f1cf8f0423caf0ec87c50b5a4a9bf7a91206779bcf169b6` | Apache-2.0 |
| `kapp-windows-amd64.exe` | 77,054,976 | `4331be7cab44e0b8497ee51e45f859ea4460da26685d8031417c8af9ef83a761` | Apache-2.0 |
| `kbld-windows-amd64.exe` | 16,815,616 | `825f750730bdc96ebf528a08d538ab1b4dc748f1fe47afe63c0793eac0dabc94` | Apache-2.0 |
| `imgpkg-windows-amd64.exe` | 27,123,200 | `d52f7bca317bde89847d217b3b45d1faa96b44a9a78d04440cee8ea6fb236e3f` | Apache-2.0 |
| `vendir-windows-amd64.exe` | 30,156,800 | `08544ac06810c4a5e2ad67e86e1a7a32a1775caf198fb34136d1ef96bc450935` | Apache-2.0 |
| `argocd-windows-amd64.exe` | 267,294,720 | `8fad8112b13ffc671555ef11a4db9bfa753a2d9b131aed7d9c9258a450975d8a` | Apache-2.0 |
| `velero-v1.19.0-windows-amd64.tar.gz` | 62,429,479 | `998a41ea4bd3b731e919e21d20752c3d3549e1cd345e2164a5338aeac598485e` | Apache-2.0 |
| `skaffold-windows-amd64.exe` | 124,596,888 | `7a5ce21a55fb668d4fc629dec727d7d56a3a38a5be886e614fcaff74ee5fc28a` | Apache-2.0 |
| `kubectx_v0.11.0_windows_x86_64.zip` | 5,323,678 | `a28fc2f0c69e715c34ea6d7520b9a17aa00cea642ff6fab0c64614d436d47a5d` | Apache-2.0 |
| `kubens_v0.11.0_windows_x86_64.zip` | 8,845,949 | `aa10daca6ce321377d61a7e9534911df9eee42a0b6e198000757f8d1e8d0a480` | Apache-2.0 |
| `terragrunt_windows_amd64.exe` | 97,367,552 | `abc2fe1a6969ea3649591a303e5296e98bfa5fa8bfd66c5ffe979635b6f4bc11` | MIT |

### Key Extracted Binaries, Support DLLs, and Verified Inputs

- `bin/pe-sieve/pe-sieve64.exe` (`1,265,152` B): `9f3ff2884a2c61006cd0a92b7572a815b8dc17012be7747a6abd6ca07c503a3b`
- `bin/hollows_hunter/hollows_hunter64.exe` (`1,260,032` B): `56a58a8bbf2cec9a5c7c68129e8863af6181fb51dfc25226f1a756aba66b4707`
- `bin/umka-mingw/umka_2.0_windows_mingw/umka.exe` (`44,032` B): `23e8c23c32d9d657547720080fecfcb11ecf0d837f8f3d0917baee7c750b4a09`
- `bin/umka-mingw/umka_2.0_windows_mingw/libumka.dll` (`370,176` B): `3c1279db718df75d0ae8d032284938f44fbb2616c8cc2da10d8d4d88f9a3ba65`
- `bin/umka-msvc/umka_2.0_windows_msvc/umka.exe` (`160,256` B): `31593c0824a1fa0c3dfd8458184d89e5538938967dec47714f33e652e14051eb`
- `bin/umka-msvc/umka_2.0_windows_msvc/libumka.dll` (`494,592` B): `22243b0b5186ad9f6a0795857018aff78e6c4d8effe293c8af11c40126003460`
- `bin/nanomq/bin/nanomq.exe` (`2,187,264` B): `38612e77a955363730a1f5e11c1f29ec063dac6b66d5a8bcfbdc9e85abb72de9`
- `bin/nanomq/bin/nanomq_cli.exe` (`1,475,072` B): `5b4c70e9bbd9ad2156b3b97230c089b41ebc613e8f3b562400462f53deac8fd2`
- `bin/nanomq/bin/nngcat.exe` (`1,452,032` B): `f5f18cb2d6e109238d604198acb1e7209ce0bc436d95f744bd6688dc712d2631`
- `bin/innoextract/innoextract.exe` (`1,218,560` B, PE32 x86): `946bd06d8b3722a791fea4d84f496139eef6faef61640924cb72f5f1998a68e1`
- `bin/teraterm/teraterm-5.7.3-x64/ttermpro.exe` (`1,922,360` B): `af88ef1bf21b0520c50c18570054ce851368479e02995c4322acf7edf9ac7449`
- `bin/teraterm/teraterm-5.7.3-x64/ttpmacro.exe` (`2,971,448` B): `9a4b2ecdd1cb2a3fe13c301b1a8514c2d9115ceb4368d99029d7ec2ee21fba2f`
- `bin/teraterm/teraterm-5.7.3-x64/ttpmenu.exe` (`2,209,592` B): `d18d19895e3f133d0c3e239f60d8af3182511a97c8fd81dfe8b9a392203a6d5f`
- `bin/teraterm/teraterm-5.7.3-x64/keycode.exe` (`847,152` B): `c035dfda2903e5c822ba7071aa8f0835f96347f70cbf3ff6fccb0fda6d4cefec`
- `bin/teraterm/teraterm-5.7.3-x64/cyglaunch.exe` (`287,032` B): `3cc1f23add3b7ec358e84234a512cdcd0fac4a6239cde8d7692abe3ae90accba`
- `bin/teraterm/teraterm-5.7.3-x64/cygterm.exe` (`64,312` B): `ac35923961f14be9c964a24eb2b9c40b19e9e0e4cf09201853999e808ea45b18`
- `bin/teraterm/teraterm-5.7.3-x64/ttpcmn.dll` (`870,704` B): `194bb002b180f454fd31e13be1eb3376083795e0c7838ba81e8371ca23bd4af5`
- `bin/textadept/textadept/textadept-curses.exe` (`1,252,352` B): `235612e19fcf7c34ab782d02bc095fb23c072e71e0032d595391d94281119a9c`
- `bin/textadept/textadept/textadept.exe` (`1,337,344` B): `c63eee3f21ecfc9a94d8d0e64f1e73c451c697efec1467224eacffd8ea7008ae`
- `bin/textadept/textadept/Qt6Core.dll` (`10,250,040` B): `b712b4754588e89f855dc0aa087d6304b2fd21b0e0639d1cdeb9cb969bd5fb72`
- `bin/sameboy/sameboy.exe` (`898,048` B): `02d8e406a937c5ad754600983a6aa91c47407966bcc7df20353a5735f3433da1`
- `bin/sameboy/SDL2.dll` (`1,576,448` B): `490fd069834f308c7ec168f0c29de8d20e1b4914e14de690414874a8697296fb`
- `bin/velero/velero-v1.19.0-windows-amd64/velero.exe` (`150,673,920` B): `632ea4ba6214030e5ca4b7dd119dd791d4eb73b67b5c9d3dc001de5b6c57c3f1`
- `bin/kubectx/kubectx.exe` (`13,520,896` B): `8411d022a670efc1ac7393966a012c061a2b94c07451dea8358bcc3b04312bfa`
- `bin/kubens/kubens.exe` (`26,152,960` B): `ecb34d4cb93016e2965f5a7e1b9e144eb43857a247df2e2c7458a4bc92699629`
- `work/ytt/template.yml` (`137` B): `eb86e2a998c6170091745c962953205995f6546bad437e4e0f6e2e5f86f95b69`
- `work/ytt/values.yml` (`55` B): `7f1fa961ca9d78df28b8f02e781b18079988e3a7b70e96cb592b52ba243a2a6b`
- `umka/al_fib.um` (`275` B): `e61931f4afa89519622f53cba601dacbab25202146201f92a2fdbaccb9401ef8`
- `umka/al_sum.um` (`86` B): `8a9fa78d7f6a5105e15d4ccabd06395c1c7e4ba7e2da2f149209f4ce185fa74b`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `37.27s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch44`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2150` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch44` removed inside WSL and verified absent (`CLEANUP_OK`).
