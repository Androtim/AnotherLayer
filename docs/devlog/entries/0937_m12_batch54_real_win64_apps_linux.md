# Entry #937: M12 Batch 54 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry937-m12-batch54`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **2 new documented Microsoft UCRT exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch54.rs` (zero duplicates with earlier batches, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `ucrtbase.dll` / `msvcrt.dll`, covering the `api-ms-win-crt-stdio-l1-1-0.dll` and `api-ms-win-crt-runtime-l1-1-0.dll` API sets).

It live-verifies **12 strictly permissive** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-53, unpacked strictly inside `/tmp/al_batch54/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning the **LLVM-MinGW 23.1.8 toolchain** (Clang 23, LLD 23, LLDB 23, LLVM binutils, and Python 3.14 DLL), **F* 2026.12.20** with bundled **Z3 5.3.0 / 4.15.3**, **Open3D 0.20.0** (`MIT`, C++ MSVC 3D viewer + `tbb12.dll`), **ONNX Runtime GenAI 0.20.0** (`MIT`, C++ MSVC DLL), and 8 established Go CLIs (Concourse `fly`, cert-manager `cmctl`, Buildkite Agent, VictoriaLogs, Azure `kubelogin`, Drone CLI, Prometheus `snmp_exporter`, and `cheat`). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `FStarLang/FStar` `v2026.12.20` (`Apache-2.0`, OCaml native theorem prover plus bundled `MIT` Z3 `5.3.0` / `4.15.3`):
   - **Unlocked `fstar.exe`** from `125/126` (`unresolved=1`: `api-ms-win-crt-stdio-l1-1-0.dll!_getc_nolock`) to **`126/126` (`unresolved=0`)**.
   - `fstar.exe --version`: printed `F* 2026.12.20 | platform=MINGW64_NT-10.0-26100_x86_64 | system=Win32 | compiler=Cherry (clang 23.1.8)` (`5,970` relocs, `70,138` SEH entries, `228,847` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1593.46ms`).
   - `fstar.exe --help`: printed full command-line manual (`exit_code=0`, `hle_errors=0`).
   - `z3.exe --version` (`5.3.0`): printed `Z3 version 5.3.0 - 64 bit` (`296/296`, `unresolved=0`, `26,396` relocs, `92,940` SEH entries, `595` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `451.66ms`).
   - **Real SMT-LIB2 satisfiability solving:** `z3.exe sat.smt2` solved `(assert (and a (not b)))` and printed `sat` with model `(define-fun b () Bool false)` and `(define-fun a () Bool true)` (`26,092` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `538.95ms`).
2. `mstorsjo/llvm-mingw` `20261215` (ISC / `Apache-2.0 WITH LLVM-exception` / `MIT` / ZPL; bundled GPL `busybox` folder deleted immediately after extraction and `mingw32-make.exe` excluded):
   - **Unlocked 57 wrapper executables** (`llvm-wrapper.exe` `46/47 -> 47/47`, `clang-target-wrapper.exe` `47/48 -> 48/48`, `clang.exe`, `clang++.exe`, `ar.exe`, `nm.exe`, etc.) via `api-ms-win-crt-runtime-l1-1-0.dll!_wperror`. At runtime each wrapper resolved `unresolved=0` with `hle_errors=0` and invoked our new `_wperror` directly (`T:\bin\clang-23: No error`, `exit_code=1` due to the wrapper's hardcoded `T:\bin` target path).
   - **Real C compilation to both ELF64 and Win64 COFF objects** using unmodified Windows `clang-23.exe` (`libLLVM-23.dll` + `libclang-cpp.dll`) on Linux:
     - `clang-23.exe -target x86_64-unknown-elf -O2 -c hello.c -o hello.o`: produced `824` B ELF64 object (`16,200` HLE calls, `dyn_load=9`, `dyn_proc=51`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `2532.04ms`).
     - `clang-23.exe -target x86_64-w64-windows-gnu -O2 -c hello.c -o hello.obj`: produced `686` B COFF object (`16,560` HLE calls, `dyn_load=9`, `dyn_proc=51`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `2452.15ms`).
   - **Real ELF64 linking:** `ld.lld.exe -e add -o hello.elf hello.o` produced a `1,072` B ELF64 binary (`2,737` HLE calls, `dyn_load=6`, `dyn_proc=32`, `hle_errors=0`, `exit_code=0`, `TerminateProcess`, `1271.04ms`).
   - **Real code formatting, demangling, binary inspection, archiving, and Win32 resource compilation:**
     - `clang-format.exe hello.c`: formatted C source cleanly (`4,043` HLE calls, `hle_errors=0`, `exit_code=0`, `2222.39ms`).
     - `clang-tidy.exe --version`: printed `LLVM version 23.1.8` (`1,006` HLE calls, `hle_errors=0`, `exit_code=0`, `2994.78ms`).
     - `llvm-nm.exe hello.o`: printed `0000000000000000 T add` and `0000000000000010 T mul` (`825` HLE calls, `hle_errors=0`, `exit_code=0`, `961.06ms`).
     - `llvm-objdump.exe -d hello.o`: disassembled `add` (`leal (%rdi,%rsi), %eax`) and `mul` (`989` HLE calls, `hle_errors=0`, `exit_code=0`, `1161.56ms`).
     - `llvm-ar.exe rcs libhello.a hello.o`: produced `972` B static archive (`871` HLE calls, `hle_errors=0`, `exit_code=0`, `981.94ms`).
     - `llvm-rc.exe /FO sample.res sample.rc`: spawned `clang-23.exe` (`exit_code=0`, `3,280` HLE calls) and produced `140` B compiled Win32 `.res` file (`787` HLE calls, `hle_errors=0`, `exit_code=0`, `3212.30ms`).
     - `llvm-cxxfilt.exe _ZN5llama5model4loadEv _Z3addii`: demangled to `llama::model::load()` and `add(int, int)` (`650` HLE calls, `hle_errors=0`, `exit_code=0`, `856.44ms`).
     - `llvm-size.exe tbb12.dll`: reported `text=232367 data=266570 dec=498937` (`669` HLE calls, `hle_errors=0`, `exit_code=0`, `888.92ms`).
     - `llvm-readelf.exe -h tbb12.dll`: dumped COFF-x86-64 headers (`712` HLE calls, `hle_errors=0`, `exit_code=0`, `1156.55ms`).
     - `lldb-dap.exe --check-python`: printed `libpython3.14.dll` (`719` HLE calls, `dyn_load=12`, `dyn_proc=42`, `hle_errors=0`, `exit_code=0`, `1042.46ms`).
     - `llvm-strings.exe --version`, `llvm-cov.exe --version`, `llvm-symbolizer.exe --version`, `llvm-objcopy.exe --version`, `llvm-pdbutil.exe --help`, `llvm-ml.exe /?`, `llvm-profdata.exe --help`: all exited `0` (`crt_exit`, `hle_errors=0`, `840-1093ms`).
     - Core DLL OS import audit: `libLLVM-23.dll`, `libclang-cpp.dll`, `liblldb.dll`, `libpython3.14.dll`, `libc++.dll`, `libomp.dll`, `libffi-8.dll`, and `libwinpthread-1.dll` each reported zero unresolved OS/CRT imports (remaining static counts are inter-DLL C++ exports loaded from sibling DLLs at runtime).
3. `concourse/concourse` `v8.3.4` (`Apache-2.0`, Go):
   - `fly.exe --version`: printed `8.3.4` (`48/48`, `unresolved=0`, `291,398` relocs, `73,582` SEH entries, `1,640` HLE calls, `dyn_load=14`, `dyn_proc=41`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `704.85ms`).
   - **Real YAML pipeline validation:** `fly.exe validate-pipeline -c pipeline.yml` printed `looks good` (`2,068` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `745.47ms`).
4. `cert-manager/cmctl` `v2.7.0` (`Apache-2.0`, Go `go1.27.5`):
   - `cmctl.exe version --client`: printed `GitVersion:"v2.7.0"` (`50/50`, `unresolved=0`, `273,752` relocs, `73,130` SEH entries, `2,256` HLE calls, `dyn_load=11`, `dyn_proc=33`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `733.83ms`).
5. `buildkite/agent` `v4.25.0` (`MIT`, Go):
   - `buildkite-agent.exe --version`: printed `buildkite-agent version 4.25.0` (`50/50`, `unresolved=0`, `255,022` relocs, `47,332` SEH entries, `2,452` HLE calls, `dyn_load=13`, `dyn_proc=32`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `520.82ms`).
6. `VictoriaMetrics/VictoriaLogs` `v1.57.0` (`Apache-2.0`, Go):
   - `victoria-logs-windows-amd64-prod.exe -version`: printed `victoria-logs-20261225-122013-tags-v1.57.0-0-g0df6f2010a` (`50/50`, `unresolved=0`, `63,108` relocs, `12,509` SEH entries, `538` HLE calls, `dyn_load=8`, `dyn_proc=21`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `175.70ms`).
7. `Azure/kubelogin` `v0.2.23` (`MIT`, Go `go1.26.10`):
   - `kubelogin.exe --version`: printed `v0.2.23` (`48/48`, `unresolved=0`, `129,746` relocs, `42,150` SEH entries, `677` HLE calls, `dyn_load=9`, `dyn_proc=32`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `405.28ms`).
8. `harness/drone-cli` `v1.9.0` (`Apache-2.0`, Go):
   - `drone.exe --version`: printed `drone version 1.9.0` (`46/46`, `unresolved=0`, `146,920` relocs, `13,560` SEH entries, `581` HLE calls, `dyn_load=8`, `dyn_proc=26`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `176.24ms`).
9. `prometheus/snmp_exporter` `v0.31.0` (`Apache-2.0`, Go `go1.27.3`):
   - `snmp_exporter.exe --version`: printed `snmp_exporter, version 0.31.0` (`50/50`, `unresolved=0`, `61,478` relocs, `12,834` SEH entries, `553` HLE calls, `dyn_load=8`, `dyn_proc=20`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `158.41ms`).
   - **Real YAML config validation:** `snmp_exporter.exe --config.file=snmp.yml --dry-run` parsed and validated the SNMP configuration (`598` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `160.05ms`).
10. `cheat/cheat` `5.1.0` (`MIT`, Go):
    - `cheat-windows-amd64.exe --version`: printed `5.1.0` (`48/48`, `unresolved=0`, `57,050` relocs, `9,657` SEH entries, `1,076` HLE calls, `dyn_load=8`, `dyn_proc=21`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `152.55ms`).
11. `isl-org/Open3D` `v0.20.0` (`MIT`, C++ MSVC 3D viewer + `tbb12.dll`):
    - Static audit confirmed `291/304` OS/CRT/Win32 exports resolved (only 13 companion `tbb12.dll` C++ exports; `tbb12.dll` itself is `112/112`, `unresolved=0`). At runtime under `--no-gpu`, `Open3D.exe` executed `2,378` HLE calls (`dyn_load=23`, `dyn_proc=41`, `hle_errors=0`, `981.69ms`) before Mesa EGL failed headless GPU init and raised `0xe06d7363`.
12. `microsoft/onnxruntime-genai` `v0.20.0` (`MIT`, C++ MSVC library DLL):
    - Static audit confirmed `495/496` OS/CRT/Win32 exports resolved (`99.8%`, only companion `onnxruntime.dll!#1` missing because the core `onnxruntime.dll` package is distributed separately).

Note: `aws/copilot-cli` `v1.34.1` (`copilot-windows-v1.34.1.exe`, `48,564,224` B) was also fetched during probing, verified to be a 32-bit x86 `PE32` binary (outside AnotherLayer's x86-64 scope), and excluded from verification.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch54.rs`)

Implemented **2 unique documented Microsoft UCRT exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`):** `_getc_nolock` (delegates directly to `human_cpp_batch40::hle_crt_fgetc_nolock`, reusing the sandboxed CRT `FILE*` stream pushback and EOF contract). Unlocks `fstar.exe` (`125/126 -> 126/126`).
- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-runtime-l1-1-0.dll`):** `_wperror` (reads a bounded UTF-16LE prefix up to 4096 code units, converts lossily to UTF-8, and delegates directly to `godot_msvcrt_gdi_final::hle_crt_perror` for unified errno formatting, `last_perror` tracking, telemetry, and stderr output). Unlocks 57 `llvm-mingw` wrapper executables.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`z3.exe` (`5.3.0` and `4.15.3`) linear integer arithmetic SMT solve:** Pure propositional SAT formulas (`sat.smt2`) solve cleanly with `exit_code=0`, whereas an integer arithmetic formula (`(+ x y) = 42`, `(- x y) = 12`) raised `CxxThrowException(.?AUfound@is_non_propositional_predicate@@)` uncaught inside both Z3 5.3.0 (`11,466` HLE calls) and Z3 4.15.3 (`9,442` HLE calls). Checking MSVC C++ catch-block matching for empty/marker exception structs used for internal solver control flow should unlock full LIA/SMT solving on Linux.
2. **`drone.exe lint drone.yml`:** Version and help succeed with `exit_code=0`, while reading `drone.yml` reports `read drone.yml: The handle is invalid.` on this older Go binary (`pref=0x400000`). Checking file-handle semantics for Go's older `ReadFile` path should unblock `drone lint`.
3. **`Open3D.exe` headless launch:** All 291 OS/Win32 exports resolve and `tbb12.dll` is `112/112`; running without a display hits Mesa EGL initialization failure (`failed to create dri2 screen`) and throws `0xe06d7363`. Retesting with a virtual/live X11/Wayland GPU display is left for GPU-enabled testing.
4. **`lldb.exe --version` stdout encoding:** `lldb-dap.exe --check-python` resolves `libpython3.14.dll` and exits `0`, while `lldb.exe --version` printed raw Python bytecode/buffer bytes before exiting `0`. Investigating the interactive console/Python init path inside `liblldb.dll` should clean up `lldb.exe` output.
5. **`llvm-mingw` `libgmp-10.dll` / `libzstd.dll`:** Both sibling DLLs in `fstar/bin/` are `100.0%` covered (`62/62` and `52/52` OS/CRT exports). Note `libgmp-10.dll` is LGPL-licensed and only bundled by upstream F*; `fstar.exe` itself is Apache-2.0 and `z3.exe` is MIT.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch54/` in WSL and were deleted completely after verification (`CLEANUP_OK: True`, never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `open3d-0.20.0-app-windows-amd64.zip` | 56,611,982 | `e10537568aa6890fc51d963d1fafcd628e6bf888ac574e84f0cb23fab05e0895` | MIT |
| `llvm-mingw-20261215-ucrt-x86_64.zip` | 190,743,735 | `3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797` | ISC / Apache-2.0-LLVM / MIT / ZPL |
| `fstar-v2026.12.20-Windows_NT-x86_64.zip` | 168,616,932 | `a79efaa60febeea37ca3937dc62615134af65712915eb67cd861bd16f742bee3` | Apache-2.0 (Z3: MIT) |
| `onnxruntime-genai-0.20.0-win-x64.zip` | 4,574,067 | `e5670877448d1ab4cf6eef2fc14c146b70600d19e7c3f5ce64325148262b04c6` | MIT |
| `fly-8.3.4-windows-amd64.zip` | 43,057,535 | `c8b4b48f8db0a6d2362b217b3a3d86b7000336ae69a6cf3425b2f9f0fc56b30b` | Apache-2.0 |
| `cmctl_windows_amd64.tar.gz` | 22,163,300 | `00bca41820ba888b997440ed952ff837a25db98d5fa9167253f36dee85958c55` | Apache-2.0 |
| `buildkite-agent-windows-amd64-4.25.0.zip` | 34,882,843 | `5b23a93882313c8ac184997206b3219fd9609337c446878e211f3a49f253c4be` | MIT |
| `victoria-logs-windows-amd64-v1.57.0.zip` | 6,490,702 | `48cb73566bec1b6ef08ecf1a36d1b4d846bdcdfdf76ab6b6687faa80baf0b883` | Apache-2.0 |
| `kubelogin-win-amd64.zip` | 24,836,980 | `5a2e51d41e0ea8107c959d35d42ff2ac9cdb22b0586faddee34186bac2ee6342` | MIT |
| `drone_windows_amd64.tar.gz` | 11,188,841 | `1762a18183d8245a857a89fcdf87bf143f654e876a6be7608a571c72e8a74549` | Apache-2.0 |
| `snmp_exporter-0.31.0.windows-amd64.zip` | 11,169,584 | `ab4388df9e098a879aec1840f58f38ac74c552a13a2567d2062dd660468c7896` | Apache-2.0 |
| `cheat-windows-amd64.exe.zip` | 5,197,464 | `a7fbdb2c02d575c2d75aa350ac25006699586edccbfce2304a01b5f518e06b80` | MIT |

### Extracted Key PE64 Binaries

- `fstar/fstar/bin/fstar.exe` (`47,140,864` B): `cae1285a02240e4d049783e13d9f340d456b898005142a575037a38ed2898b55`
- `fstar/fstar/lib/fstar/z3-5.3.0/bin/z3.exe` (`28,559,872` B): `78e1edbcb6891f0131aab333072d6b493ba4dafecd24ff250e33b70fe616a242`
- `fstar/fstar/lib/fstar/z3-4.15.3/bin/z3.exe` (`17,802,240` B): `9e4b831f9d50ce8f314b479b0fef18730b4006c719b069840e23075338fe101a`
- `llvmmingw/.../bin/clang-23.exe` (`94,720` B): `a4cbc13de7573d93b71678986e49252aaf70708170d18e88fee72ac1654da6b5`
- `llvmmingw/.../bin/clang.exe` (`13,312` B): `40c541726fcbe8ebb78f54f13c0a5303b82ce20d0b192ab18a6034444ef852ed`
- `llvmmingw/.../bin/clang++.exe` (`13,312` B): `40c541726fcbe8ebb78f54f13c0a5303b82ce20d0b192ab18a6034444ef852ed`
- `llvmmingw/.../bin/clang-format.exe` (`77,312` B): `d5a616d893b5ac7baf5ff23bec03412a0f83c43e192ce58c2d38fe35010654f0`
- `llvmmingw/.../bin/clang-tidy.exe` (`7,508,992` B): `d9858fc3c8dd4d4c0660b1ea6129b5c13ae8fdb19936c749584ab30d29e027cb`
- `llvmmingw/.../bin/ld.lld.exe` (`5,184,000` B): `73c5c9d58756c7c7a1673c5f4280f1226fafc4bbecf8e3503095e4f195e8b38e`
- `llvmmingw/.../bin/lldb.exe` (`74,240` B): `52f761d6a219f74eadeb85bbc73221738e51b7057f66ccc5e3c6fc1b2649715c`
- `llvmmingw/.../bin/lldb-dap.exe` (`752,128` B): `ee19831d484714428e52b893e80e6beeac11111a82df92715ea30c04fd5273d3`
- `llvmmingw/.../bin/llvm-ar.exe` (`65,024` B): `e1d2f9a18326eac46b20443f47f0d8ec731e5461d77d05efb6321d6d7816f2c1`
- `llvmmingw/.../bin/llvm-nm.exe` (`126,976` B): `6af7d3cdf6368de52c759be27ee3ec2dfbf493c2f8eac61adb414d0f6ca45071`
- `llvmmingw/.../bin/llvm-objdump.exe` (`839,168` B): `2430f6bd7724b1fa587ef27564cbce5e19d37144d3e0103107e27ca44dd33474`
- `llvmmingw/.../bin/llvm-objcopy.exe` (`188,416` B): `2836cb6fb17e56baf42f3b032e717e2ba6724d20404ba18c0efcba4c065f8c1c`
- `llvmmingw/.../bin/llvm-rc.exe` (`153,600` B): `75c48cb61abd411b0e3dc436990ebcf1f6624853b131e9057c8beec03ac7062c`
- `llvmmingw/.../bin/llvm-readelf.exe` (`1,651,200` B): `9f6daedb71e12c3d7f460ec2f6de537dfa4eba4f788866ed9c472a815c94733e`
- `llvmmingw/.../bin/llvm-cxxfilt.exe` (`22,528` B): `05735777f3dfb6a97921a63df9b1096500acfb51e0b44f7065bbceb703051d65`
- `llvmmingw/.../bin/llvm-size.exe` (`62,976` B): `a74d0ea0b9bcd1c9f8a3258c0ad9ea978b589a063991e1c18119c6e2e70bbe63`
- `llvmmingw/.../bin/llvm-strings.exe` (`22,528` B): `c9272136556952146a844e4ac1973d6a6e837212d73d22f34f0661441c4e30df`
- `llvmmingw/.../bin/llvm-cov.exe` (`330,240` B): `01cfce77c0afd98ef8f1a8b40e7b0f4f42608152e9b940f4986195634425112d`
- `llvmmingw/.../bin/llvm-symbolizer.exe` (`74,752` B): `246d718e3fde4a394a88bce4cc0135c5deb09596c78ffc24433c51b28788d295`
- `llvmmingw/.../bin/llvm-pdbutil.exe` (`656,384` B): `e0051fe4934b8b1feae44ae416f4e6b12a452e834eed8621355273b4aa0ad535`
- `llvmmingw/.../bin/llvm-ml.exe` (`45,568` B): `1eac2cd0892751e08f50049e3f2bfc4d003b0156bc34791e0e47c0af3f215f4e`
- `llvmmingw/.../bin/llvm-profdata.exe` (`315,904` B): `5f01cdb3e355f73cab902e484f5d46b5c4de073f16ec7574f44c640f76abd7d4`
- `llvmmingw/.../bin/libLLVM-23.dll` (`77,679,104` B): `0d45b741eb009db0d478f3f841de6c43db01f3a3b0cecd1f08091ceccc6961ad`
- `llvmmingw/.../bin/libclang-cpp.dll` (`49,637,376` B): `e1e539423f9d29467aa3b163e3381b221165262f60686a9352e031e228d30f05`
- `llvmmingw/.../bin/liblldb.dll` (`16,828,928` B): `04c995e6bcde3573264e7e9dbb1e42db7d7957ce01406468c677e27af5172717`
- `llvmmingw/.../bin/libpython3.14.dll` (`5,107,712` B): `1be6bc80b3b8ed8f68fee0dd02fc41120f779c8b17e9fd5936bd0a38304195e5`
- `llvmmingw/.../bin/libc++.dll` (`1,992,192` B): `fc83b65b85a968cb94d0286ded745684281cac76b3974bfe305fa06fcd1508c1`
- `llvmmingw/.../bin/libunwind.dll` (`178,176` B): `5ae61366d91c00382d6062f50c341f727fb7ca910fd1c72c3cc1d8423db15fb5`
- `open3d/Open3D/Open3D.exe` (`110,516,224` B): `c42509fe586f53d0e5e4faad9157002b6e08f8a7c82a814b77850667a0a9cd26`
- `open3d/Open3D/tbb12.dll` (`501,248` B): `c073c127ce88647a5b58c1ae81c17777a66f37e2d3c9c7d5825e968c7f735b76`
- `ortgenai/.../lib/onnxruntime-genai.dll` (`10,316,088` B): `70b192131937f8656ab635ab20a1148e8ef05b381df08d4b27de2672cecac07a`
- `fly/fly.exe` (`104,268,288` B): `da26cac4cd01463736fc3bf8f405534d6301692e287ebfdeba744ea518522e10`
- `cmctl/cmctl.exe` (`71,608,320` B): `9622ab5fe3add38ae9ef6baedfa5b07d42e3980f63254ee22da601c21b33be02`
- `buildkite/buildkite-agent.exe` (`76,018,176` B): `db00a4f62872e898a3f76d8b8a2e4360e5b836b50b35933ba835c321867dfe42`
- `vlogs/victoria-logs-windows-amd64-prod.exe` (`16,690,688` B): `a7fef16d1302cd5acd68a8dbcc816efda37a53bfd40f22db618d5da8d77cdbf5`
- `kubelogin/bin/windows_amd64/kubelogin.exe` (`55,462,400` B): `a111f4cfd8a2071fee4c98364dd38f72d033b90a9fe44f3925b415c721d371cc`
- `drone/drone.exe` (`23,458,816` B): `1b1292dd81aabd2db6a70ffbf6743bf044de2ca39cb73b919862f1d85a3c58d7`
- `snmp/snmp_exporter-0.31.0.windows-amd64/snmp_exporter.exe` (`20,593,152` B): `941971eb7f9455948443a5aa95ae7c6d8149ee194f6a1b99755884049423f788`
- `cheat/cheat-windows-amd64.exe` (`13,882,880` B): `b74f444e2f60f4f00d42922baa09537b696651d9559fd81b89ea4c7561e7d3ef`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `34.35s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch54`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`12.27s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2283` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch54` removed inside WSL and verified absent (`CLEANUP_OK: True`).
