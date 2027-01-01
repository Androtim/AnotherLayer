# Entry #947: M12 Batch 57 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry947-m12-batch57`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **8 new documented Win64 OS/CRT/PSAPI/Advapi32 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch57.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `psapi.dll`, `ucrtbase.dll` / `msvcrt.dll`, `kernel32.dll` / `kernelbase.dll`, and `advapi32.dll`), plus **1 general runtime module fix** adding `"mswsock.dll"` to the synthetic HLE DLL table in `crates/al-runtime/src/linux64_exec.rs` so dynamic `LoadLibrary` lookups for Winsock extensions succeed on Linux.

It live-verifies **10 strictly permissive (`MIT` / `Apache-2.0` / `BSD-3-Clause`)** official, unmodified Windows x64 open-source releases (11 archives total including backup `cobalt.rs`, zero overlap with Batches 1-56 across all prior devlog entries, unpacked strictly inside `/tmp/al-m12-batch57/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu --guest-args ...` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `leanprover/elan` `v4.5.0` (`Apache-2.0`, Rust MSVC Lean 4 toolchain manager):
   - **Unlocked `elan-init.exe`** from `248/249` (`unresolved=1`: `psapi.dll!GetProcessImageFileNameW`) to **`249/249` (`unresolved=0`)**.
   - `--version`: printed `elan-init 4.5.0 (36ddaff58 2026-11-30)` (`21,356` relocs, `13,379` SEH entries, `193` HLE calls, `dyn_load=2`, `dyn_proc=5`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `128.20ms`).
   - `--help`: printed full installer CLI reference (`382` HLE calls, `dyn_load=2`, `dyn_proc=5`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `138.35ms`).
2. `OpenMathLib/OpenBLAS` `v0.3.34` (`BSD-3-Clause`, C + Fortran + ASM scientific BLAS/LAPACK library):
   - **Unlocked `bin/libopenblas.dll`** (`51.4 MB`) from `143/144` (`unresolved=1`: `msvcrt.dll!_cprintf`) to **`144/144` (`unresolved=0`)**.
3. `osqp/osqp` `v1.0.0` (`Apache-2.0`, C MSVC 2022 convex quadratic programming solver):
   - Static audit confirmed `lib/libosqp.dll` resolves **`56/56` (`unresolved=0`)** out of the box.
4. `dafny-lang/dafny` `v4.11.0` (`MIT`, C# / .NET formal verification compiler plus bundled C++ Z3 SMT solvers):
   - **Unlocked `dafny/hostfxr.dll`** from `128/129` (`unresolved=1`: `api-ms-win-crt-runtime-l1-1-0.dll!_wcserror_s`) to **`129/129` (`unresolved=0`)**.
   - Live `Dafny.exe --version` progressed past the earlier `Failed to load the dll from [T:\hostfxr.dll], HRESULT: 0x8007007F` failure (`104` HLE calls) into initializing `hostfxr.dll` (`24,252` HLE calls, `21,370` CRT heap calls, `dyn_load=11`) before stopping at `Failed to load the dll from [T:\coreclr.dll], HRESULT: 0x8007007F` (33 remaining exports in `coreclr.dll`, noted under Follow-Up Findings).
   - **Real SMT-LIB2 solving with bundled `z3-4.14.1.exe` (`168/168`, `unresolved=0`):**
     - `--version`: printed `Z3 version 4.14.1 - 64 bit` (`783` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `442.85ms`).
     - `tiny.smt2` (`QF_LIA`: `x + y = 10`, `x - y = 4`): printed `sat`, `((x 7) (y 3))` (`25,862` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `512.19ms`).
   - **Real SMT-LIB2 solving with bundled `z3-4.12.1.exe` (`169/169`, `unresolved=0`):**
     - `--version`: printed `Z3 version 4.12.1 - 64 bit` (`784` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `484.82ms`).
     - `tiny.smt2`: printed `sat`, `((x 7) (y 3))` (`38,205` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `601.34ms`).
5. `questdb/questdb` `10.4.0` (`Apache-2.0`, Java OpenJDK HotSpot runtime plus C/SIMD native JNI libraries):
   - **Unlocked `lib/libquestdb.dll`** from `190/191` (`unresolved=1`: `KERNEL32.dll!GetVolumePathNameA`) to **`191/191` (`unresolved=0`)**.
   - **Unlocked HotSpot `bin/server/jvm.dll`** (`15.5 MB`) from `290/294` (`unresolved=4`: `ADVAPI32.dll!SetFileSecurityA`, `KERNEL32.dll!AllocateUserPhysicalPages`, `FreeUserPhysicalPages`, `MapUserPhysicalPages`) to **`294/294` (`unresolved=0`)**.
   - `questdb.exe` (`93/93`, `unresolved=0`) and `questdbr.dll` (`104/104`, `unresolved=0`) resolved completely; `questdb.exe -h` printed full usage (`Usage: .../questdb.exe [start|stop|status|install|remove] [-d dir] [-f] [-j JAVA_HOME] [-t tag]`, `24` HLE calls, `hle_errors=0`, `exit_code=55` usage, `crt_exit`, `23.10ms`).
6. `pulumi/pulumi` `v3.284.0` (`Apache-2.0`, Go infrastructure-as-code CLI and language host suite):
   - **Unlocked `pulumi.exe version`** from `panic: Failed to load mswsock.dll: The specified module could not be found.` by registering `"mswsock.dll"` in `crates/al-runtime/src/linux64_exec.rs` synthetic HLE module handles.
   - `pulumi.exe version`: printed `v3.284.0` (`50/50`, `unresolved=0`, `494,102` relocs, `91,074` SEH entries, `4,536` HLE calls, `mswsock.dll=1`, `dyn_load=25`, `dyn_proc=74`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,019.48ms`).
   - `pulumi.exe --help`: printed full Pulumi CLI reference (`4,845` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `920.49ms`).
   - `pulumi-language-go.exe --help` (`48/48`, `1,614` HLE calls, `exit_code=0`, `279.70ms`) and `pulumi-language-python.exe --help` (`48/48`, `1,739` HLE calls, `exit_code=0`, `290.70ms`) both exited cleanly.
7. `containers/podman` `v6.2.1` (`Apache-2.0`, Go remote container CLI and helpers):
   - `podman.exe --version`: printed `podman version 6.2.1` (`50/50`, `unresolved=0`, `154,512` relocs, `31,438` SEH entries, `1,375` HLE calls, `dyn_load=18`, `dyn_proc=46`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `300.65ms`). Note: logged non-fatal WMI `0x80040154` message.
   - `podman.exe --help`: printed command listing (`1,319` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `305.08ms`).
   - `gvproxy.exe -h`: printed usage (`50/50`, `400` HLE calls, `hle_errors=0`, `exit_code=0`, `122.89ms`).
   - `win-sshproxy.exe -h`: displayed usage via `MessageBoxW` (`48/48`, `277` HLE calls, `hle_errors=0`, `exit_code=10` usage, `81.01ms`).
8. `vmware/govmomi` `v0.56.2` (`Apache-2.0`, Go VMware vSphere CLI):
   - `govc.exe version`: printed `govc 0.56.2` (`48/48`, `unresolved=0`, `191,154` relocs, `46,507` SEH entries, `452` HLE calls, `dyn_load=7`, `dyn_proc=15`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `261.43ms`).
   - `govc.exe -h`: printed full command reference (`903` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `268.12ms`).
9. `kubernetes-sigs/aws-iam-authenticator` `v0.7.25` (`Apache-2.0`, Go Kubernetes IAM authenticator):
   - `aws-iam-authenticator_0.7.25_windows_amd64.exe version`: printed `{"Version":"0.7.25","Commit":"ec3398087e543f86e7ef68f8f6bdda9d6dc8f954"}` (`48/48`, `unresolved=0`, `145,234` relocs, `27,797` SEH entries, `1,284` HLE calls, `dyn_load=8`, `dyn_proc=26`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `308.15ms`).
   - `--help`: printed command listing (`1,430` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `297.21ms`).
10. `zellij-org/zellij` `v0.46.2` (`MIT`, Rust MSVC terminal workspace multiplexer):
    - `zellij.exe --version`: printed `zellij 0.46.2` (`494/494`, `unresolved=0`, `25,886` relocs, `84,932` SEH entries, `9,645` HLE calls, `dyn_load=4`, `dyn_proc=11`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `580.09ms`).
    - `zellij.exe --help`: printed full command listing (`12,603` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `587.72ms`).
    - `zellij-terminal.exe --help`: exited `0` (`109/109`, `unresolved=0`, `206` HLE calls, `hle_errors=0`, `40.82ms`).
11. `Cobalt-org/cobalt.rs` `v0.20.4` (`Apache-2.0`, Rust MSVC static site generator, bonus archive):
    - `--version`: printed `cobalt-bin 0.20.4` (`166/166`, `unresolved=0`, `1,283` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `123.26ms`).
    - `--help`: printed CLI usage (`2,209` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `134.58ms`).
    - **Real static site build (`build`):** rendered Markdown + Liquid template into `_site/index.html` (`<html><body><h1>Hello AnotherLayer</h1>\n<p>Verified on Linux!</p>\n</body></html>`), printed `Build successful` (`36,031` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `258.81ms`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch57.rs`)

Implemented **8 unique documented exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`psapi.dll` (1 export):**
  - `GetProcessImageFileNameW` (UTF-16LE counterpart to `gui_apps_batch12::hle_k32_get_process_image_file_name_a`, unlocks `leanprover/elan` `elan-init.exe`).
- **`ucrtbase.dll` / `msvcrt.dll` (2 exports):**
  - `_wcserror_s` (reuses `cli_batch7_ext::hle_crt_strerror_s` and converts to UTF-16LE, unlocks `dafny/hostfxr.dll`).
  - `_cprintf` (safe non-variadic sandboxed Win64 ABI handler validating the format pointer and returning bounded length, unlocks `OpenBLAS` `libopenblas.dll`).
- **`kernel32.dll` / `kernelbase.dll` (4 exports):**
  - `GetVolumePathNameA` (delegates directly to `cli_batch4_ext::hle_get_volume_path_name_w` via UTF-16 conversion, sharing sandbox path validation and root-stripping logic, unlocks `questdb/lib/libquestdb.dll`).
  - `AllocateUserPhysicalPages` (sandboxed unprivileged AWE contract: clears `*NumberOfPages = 0` and fails with `ERROR_PRIVILEGE_NOT_HELD`, unlocks HotSpot `jvm.dll`).
  - `FreeUserPhysicalPages` (clears `*NumberOfPages = 0` and returns `FALSE` / `ERROR_INVALID_PARAMETER`).
  - `MapUserPhysicalPages` (returns `FALSE` / `ERROR_INVALID_PARAMETER`).
- **`advapi32.dll` (1 export):**
  - `SetFileSecurityA` (validates path and descriptor pointers and succeeds as a sandboxed no-op without modifying host permissions, unlocks HotSpot `jvm.dll`).

## General Runtime Fix (`crates/al-runtime/src/linux64_exec.rs`)

- Added `"mswsock.dll"` to the synthetic HLE DLL table next to `"psapi.dll"` and `"ncrypt.dll"` so `LoadLibrary` resolves `mswsock.dll` exports (`AcceptEx`, `GetAcceptExSockaddrs`) that were already implemented in `al-hle`. This fixed the `pulumi.exe version` panic (`Failed to load mswsock.dll`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`.NET` `coreclr.dll` (Dafny `v4.11.0`):** `hostfxr.dll` now loads completely (`129/129`, `24,252` HLE calls). `coreclr.dll` remains at `341/374` (`33` unresolved exports including `_itow_s`, `_ltow_s`, `_copysign`, `iswascii`, `CopyContext`, `GetNumaProcessorNodeEx`, `GetSystemDefaultLCID`, `GetThreadIdealProcessorEx`, `RtlInstallFunctionTableCallback`, `SetThreadIdealProcessorEx`, `WerRegisterRuntimeExceptionModule`, and `CoGetContextToken`), which is why `Dafny.exe` stops with `HRESULT 0x8007007F` when loading `coreclr.dll`.
2. **OpenJDK `java.exe` / `keytool.exe` sibling DLL discovery:** `bin/server/jvm.dll` now resolves `294/294` (`unresolved=0`) and `lib/libquestdb.dll` resolves `191/191` (`unresolved=0`). Launching `java.exe -version` currently prints `Error: could not find java.dll` because `al-run`'s synthetic exe path does not yet resolve OpenJDK's sibling `bin/java.dll` lookup relative to the executable directory.
3. **`questdb/bin/msvcp140.dll` static audit:** Reports `184/193` (`9` unresolved entries: `btowc`, `_set_new_handler`, `_Getdays`, `_Getmonths`, `_Gettnames`, `_Strftime`, `_W_Gettnames`, `_Wcsftime`, `__uncaught_exception`).
4. **Permissive license check skips:** `alire-project/alire` (`GPL-3.0`), `eza-community/eza` (`EUPL-1.2`), and `charmbracelet/crush` (`NOASSERTION`) were excluded after inspecting repository SPDX licenses.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al-m12-batch57/` in WSL and were deleted completely after verification (`CLEANUP_OK: True`, never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `osqp-v1.0.0-windows-2022.tar.gz` | 88,838 | `faa5ae4fed6366ef2d5da5656c3a8895f975aa3c9ea80fafff36ab537b059513` | Apache-2.0 |
| `OpenBLAS-0.3.34-x64.zip` | 40,860,061 | `e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b` | BSD-3-Clause |
| `dafny-4.11.0-x64-windows-2022.zip` | 66,173,183 | `3653f05a111ca21e234709ea7b25ce96083fd6c6f10484256ba54110dbc0654d` | MIT |
| `questdb-10.4.0-rt-windows-x86-64.tar.gz` | 93,772,989 | `a96581871d8fcc5a5e0b3addbb33a2a3f980b6b73ad05b3caeca864e139553d6` | Apache-2.0 |
| `pulumi-v3.284.0-windows-x64.zip` | 88,111,130 | `7e997cccc0dae7d276ecb37a348d32108aff8af91d2db45c3d2f26f30f153fff` | Apache-2.0 |
| `podman-remote-release-windows_amd64.zip` | 32,765,491 | `a42468966997bade4e161b8a5aac96f757f4f88e5d5aa8a4ccaa4e3c089bd55d` | Apache-2.0 |
| `govc_Windows_x86_64.zip` | 18,867,793 | `c9a050960da949317da230b0def5aa480a4138db96968d6919afd0c9a19f6b40` | Apache-2.0 |
| `elan-x86_64-pc-windows-msvc.zip` | 2,606,792 | `299606d5465efeb44be5601366c4867e668ca0bad96cf3d4e25654f8e271853c` | Apache-2.0 |
| `zellij-no-web-x86_64-pc-windows-msvc.zip` | 34,619,135 | `bc6abd0fd37b67ca01ce64837c428cf9034154c3bc52edb2969387a5f9d2baa1` | MIT |
| `aws-iam-authenticator_0.7.25_windows_amd64.exe` | 34,941,952 | `a57c04ef0272020ed8560cc76d3d526c57e34f724499dafe41e0689d01e5cb3e` | Apache-2.0 |
| `cobalt-v0.20.4-x86_64-pc-windows-msvc.zip` | 3,717,778 | `19c4ed116c4336d4c3bf0826ac11edb66a43713445d747a9357e78e9b1dec5e8` | Apache-2.0 |

### Extracted Key PE64 Binaries

- `osqp/lib/libosqp.dll` (`191,716` B): `98f5a3477f2be0e67409e20f7fe8100affdc2008ca2b3dc82cdaf24c4bf7289b`
- `openblas/bin/libopenblas.dll` (`51,379,251` B): `0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e`
- `elan/elan-init.exe` (`6,094,336` B): `38725a604423d63295392fd3b190a1ef3e4c7fff81167e082e8f4de5627545a2`
- `dafny/dafny/Dafny.exe` (`150,016` B): `aebb6e5ea4aa1a8ba5432ee214c47255fd7aa5a583f5cac8e83d27d9992c4dd0`
- `dafny/dafny/DafnyDriver.exe` (`150,016` B): `eac72efd10b3f15edc8995fee2460749994d4c1222b3c5d76a513aa5b8892abb`
- `dafny/dafny/DafnyServer.exe` (`150,016` B): `35c433dc6fa3c735ae15ba333a4b4f1a274741bda596992e6cf136f4f4ccf951`
- `dafny/dafny/hostfxr.dll` (`363,280` B): `908941f601e2243865a2e8704016c68fc6181d42c2a7d54027e1751856228a70`
- `dafny/dafny/coreclr.dll` (`5,014,800` B): `560888146a1a06430a8423e527e573e1fc8d2b74393fdc23669fd085221dbc94`
- `dafny/dafny/z3/bin/z3-4.12.1.exe` (`27,746,304` B): `53aca6c734e7d012ec07fe626bba1e3921269777133ce58784d26c4552e3fe0b`
- `dafny/dafny/z3/bin/z3-4.14.1.exe` (`29,888,512` B): `4126fadf6068d6409030304c1b8d970d12627dc6fbe1e6888172b0974e8f5f91`
- `questdb/questdb-10.4.0-rt-windows-x86-64/bin/questdb.exe` (`188,253` B): `757c9936d5da2f882a44caad1a22bfe61ca4be9f63a71b047e8f312be2d496d2`
- `questdb/questdb-10.4.0-rt-windows-x86-64/bin/java.exe` (`50,296` B): `4493cde78444b0199a001c9f436986a2db65f46cc0f94baf0ccdff52f5799b8e`
- `questdb/questdb-10.4.0-rt-windows-x86-64/bin/keytool.exe` (`24,704` B): `30027c2467200ea0244fd4a8d21eb033634c5b1de36967e18d78868dfaa1e309`
- `questdb/questdb-10.4.0-rt-windows-x86-64/bin/server/jvm.dll` (`15,526,520` B): `564601cb17554f701b7de65ed96304e8c48a1692fb49a5d1568cb4100876b01c`
- `questdb/questdb-10.4.0-rt-windows-x86-64/lib/libquestdb.dll` (`2,456,576` B): `aba05f8ec196dd9a7a3c2af89f4ffbec3a6dbe8a32b4114cdbc572b3dc31fd88`
- `questdb/questdb-10.4.0-rt-windows-x86-64/lib/questdbr.dll` (`8,438,272` B): `fa659fdd03d7a21385b4b0f87fb07f9b4e74a9160aa2f336dddb8aaab02a915a`
- `pulumi/pulumi/bin/pulumi.exe` (`110,546,104` B): `01a46e32a39ab687007ddd24d256afc5f937a8b95d0af1faa2f3c3149627ad46`
- `pulumi/pulumi/bin/pulumi-language-go.exe` (`27,078,328` B): `c4187d3791aaa319aae418a40b764864e52e4c61a4aa8ade1c96a8264e70a99e`
- `pulumi/pulumi/bin/pulumi-language-python.exe` (`26,745,528` B): `f66bfd84307a253a477b408fd68ae5b46ff6263980e40b291f43e31faca27feb`
- `podman/podman-6.2.1/usr/bin/podman.exe` (`47,696,896` B): `4166e0e76e23da73790ae55eee1a028734e182e252c7610d39e4445bb01d7c2b`
- `podman/podman-6.2.1/usr/bin/gvproxy.exe` (`13,991,424` B): `b121cd05f5f8beb82d93598a074715e7b686adddd7382080e49dd0bc39bf3aa2`
- `podman/podman-6.2.1/usr/bin/win-sshproxy.exe` (`5,651,968` B): `6b521a988ce3b493cbcbb3266eb08193e82066dbcd65a540e9245c16fdf99cda`
- `govmomi/govc.exe` (`50,549,248` B): `9b666687b291cf691193a697555e2cc65d76abb15a95ceb87429e330b9568c52`
- `aws_iam/aws-iam-authenticator_0.7.25_windows_amd64.exe` (`34,941,952` B): `a57c04ef0272020ed8560cc76d3d526c57e34f724499dafe41e0689d01e5cb3e`
- `zellij/zellij.exe` (`80,186,368` B): `dd65f77aca502ee7b31b498d234ae05fd530c1e1b27256196959d2cb69e43736`
- `zellij/zellij-terminal.exe` (`403,456` B): `b8e70a5e58a48140ddd94cd6da3c6f7f785f084cf9ddc82b63252d5c10f15750`
- `cobalt/cobalt.exe` (`8,423,936` B): `dc0d2f3f3cf9d5a62a9d523d64548deb7d248ff0a56a022da7d5c0ccf5974845`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 28s`).
  - `cargo test -p al-hle --lib -j 3`: passed (`1389 passed; 0 failed; 1 ignored; 10.81s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`1m 03s`).
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2333` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al-m12-batch57` removed inside WSL and verified absent (`CLEANUP_OK: True`).
