# Entry #688: M12 `zig cc` Full Link & Execution and `renderdoccmd.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry688-m12-zig-cc-link-and-renderdoccmd-runtime-fixes`
**Milestone:** M12 (App Compatibility)

## Summary

Completed end-to-end compilation, linking, and execution of a multi-function C program (`fixtures/hello_c.c` to `out/hello_c.exe`) using unmodified cached `zig.exe` `0.17.1` (`zig cc`) under `al-run --exec <exe> --no-gpu` on Linux WSL, and downloaded and live-tested unmodified official prebuilt `RenderDoc` `1.47` Win64 portable (`baldurk/renderdoc`, MIT, C++ MSVC).

- **`zig.exe` `0.17.1` (`zig cc`) full C compile, link, and execute (MIT):** After fixing three child-process bugs inside `crates/al-runtime/src/linux64_exec.rs` and `crates/al-runtime/src/linux64_exec/symbol_table.rs`, `zig cc -c fixtures/tiny.c -o out/tiny.obj` exited `0` (`10,081` B Win64 COFF), `zig cc -c fixtures/mingw_getsp.S -o out/getsp.obj` exited `0` (`324` B Win64 COFF), and `zig cc fixtures/hello_c.c -o out/hello_c.exe` completed `470/470` consecutive child `zig.exe clang -cc1` runs (`exit_code=0`, `nonzero=0`, `hle_errors=0`, `wx_violations=0`), linking a `839,680` B Win64 PE32+ executable (`out/hello_c.exe`, `102/102` Linux HLE imports resolved). Running the freshly linked `out/hello_c.exe` under `al-run --exec` printed `ZIGCC688 fib(20)=6765 sum=51 fnv1a=0x7159b0dd` (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `266.05 ms`), matching the Python reference exactly.
- **`RenderDoc` `1.47` Win64 portable (`renderdoccmd.exe`, MIT, C++ MSVC, `577,312` B + `27.7 MB` `renderdoc.dll`):** Dynamically loaded `renderdoc.dll` (including its 1 `mwaitx` AMD-ISA rewrite site at RVA `0x010fe8ca` and `59,050` SEH entries) and passed `--version`, `version`, `--help`, `help convert`, `help capture`, `help thumb`, `convert --help`, and `vulkanlayer --explain` with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`. `capture --help` raised `CxxThrowException` (`0xe06d7363`), which is currently handled as a terminal exit in `hle_vcrt_cxx_throw_exception`.

## `al-runtime` Fixes (`crates/al-runtime/src/linux64_exec.rs`, `symbol_table.rs`)

1. **Preserve child primary thread handle lifetime across `CloseHandle(hProcess)` (`conpty_child_threads`, `close_conpty_child_handle`):**
   - Previously, `hle_close_handle` checked `thread_handle` inside `conpty_children`. When Zig `0.17.1` called `NtClose(hProcess)` before `NtClose(hThread)`, removing `hProcess` from `conpty_children` immediately orphaned `hThread`, causing `NtClose(hThread)` to return `0xC0000008` (`STATUS_INVALID_HANDLE`).
   - Added `conpty_child_threads: Mutex<BTreeSet<u64>>` and extracted `close_conpty_child_handle`, ensuring closing `hProcess` and `hThread` succeeds in either order and rejects double-close attempts.
2. **Return real child `ExitStatus` and PID from `NtQueryInformationProcess(ProcessBasicInformation)` (`fill_child_process_basic_info`, `hle_nt_query_information_process`):**
   - Previously, `ntdll.dll!NtQueryInformationProcess` fell straight through to `al-hle`'s `cli_batch3_ext` handler, which always wrote hardcoded `ExitStatus = 0x103` (`STILL_ACTIVE`). Zig `0.17.1`'s `childWaitWindows` truncated `0x103` to `u8`, interpreting clean child exits as exit code `3`.
   - Stored `pid: u32` in `ConPtyChildState` and intercepted `ntdll.dll!NtQueryInformationProcess` in `symbol_table.rs`. When `ProcessInformationClass == 0` (`ProcessBasicInformation`) targets a tracked child handle in `conpty_children`, the handler writes the child's actual `poll_exit_code()`, `child_pid`, and parent PID (`std::process::id()`), forwarding all other handles/classes to `cli_batch3_ext::hle_nt_query_information_process`.
3. **Avoid 1,024-argument silent truncation in `CreateProcessA/W` child command-line parsing (`split_win32_child_args`, `MAX_CREATE_PROCESS_ARGS = 4096`):**
   - Previously, `resolve_sandboxed_pe64_target` called `conpty_linux::parse_win32_command_line`, which stopped silently at `MAX_CONPTY_ARGS = 1024`. When Zig compiled `.S` assembly files (`mingw_getsp.S`, `mingw_longjmp.S`), it emitted both `-Xclang -target-feature -Xclang ...` and `-Xclangas -target-feature -Xclangas ...`, exceeding `1,024` tokens and truncating the child command line mid-flag (`zig: error: argument to '-Xclangas' is missing (expected 1 value)`).
   - Replaced that call in `resolve_sandboxed_pe64_target` with `split_win32_child_args`, preserving standard Win32 backslash/quote rules up to `4,096` arguments and failing closed with `ERROR_ACCESS_DENIED` on NUL bytes, length over `MAX_CREATE_PROCESS_STR_LEN`, or overflow past `MAX_CREATE_PROCESS_ARGS`.

Unit tests added in `crates/al-runtime/src/linux64_exec/tests.rs`:
- `entry688_close_handle_keeps_child_thread_handle_valid_after_process_close`
- `entry688_fill_child_process_basic_info_writes_exit_status_and_pids`
- `entry688_split_win32_child_args_handles_over_1024_args_and_fails_closed`

## Official Binaries & Fixtures

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w106_688/` (reusing cached `zig.exe` `0.17.1` from `w105_684`).

- `RenderDoc_1.47_64.zip` (`101,729,763` B): `b51712e58d40066b34ca30c7869d15f72e4b5c001b2d92232f6783a636d5a3c1`
  URL: `https://renderdoc.org/stable/1.47/RenderDoc_1.47_64.zip`

| Binary | Size | SHA-256 | `--inspect-only` Profile |
| :--- | :---: | :--- | :--- |
| `renderdoccmd.exe` | `577,312` B | `25ea19261594486fc5ece4322b4e923df36842f059854a4279a01db2bc1734ad` | 7 sections, 6 reloc blocks / 438 entries, 0 TLS, 730 SEH, 47,367 insns, 185/201 Linux HLE handled (16 unresolved are all sibling `renderdoc.dll` exports) |
| `renderdoc.dll` | `27,706,656` B | `a81e3f5fda89039886f34ed6d34b6718a399cb230204d43011d90687c4da4726` | 9 sections, 149 reloc blocks / 14,576 entries, 448 B TLS (2 callbacks), 59,050 SEH, 4,847,198 insns, 1 AMD-ISA rewrite (`mwaitx` at RVA `0x010fe8ca`), 408/410 Linux HLE handled |
| `qrenderdoc.exe` | `13,700,896` B | `787e3c60c4777ae46cd6c9847be49599ba5c083c554d102502b080c03d5c2f14` | 8 sections, 410 reloc blocks / 51,090 entries, 8 B TLS (0 callbacks), 33,763 SEH, 1,778,960 insns, 133/3,465 Linux HLE handled (3,332 unresolved are Qt5/Python/shiboken2/renderdoc/MSVCP140 C++ symbols) |
| `out/hello_c.exe` (linked by `zig cc`) | `839,680` B | `143b1c2770bbbc5e7ea63a58c0bc60a1b3332a1110da0f97a986d3d05c9da889` | 7 sections, 9 reloc blocks / 222 entries, 24 B TLS (2 callbacks), 851 SEH, 112,498 insns, 102/102 Linux HLE handled (`unresolved=0`) |

### Out-of-Scope / Remaining Inspection Notes

- `renderdoc.dll` `--inspect-only` Linux coverage reported 2 unresolved entries: `api-ms-win-crt-heap-l1-1-0.dll!_free_base` and `api-ms-win-crt-heap-l1-1-0.dll!_malloc_base`. Both symbols already exist in `symbol_table.rs` under `ucrtbase.dll` and `renderdoc.dll` loaded cleanly at runtime via `renderdoccmd.exe`.
- `qrenderdoc.exe` `--inspect-only` reported `3,332` unresolved symbols in Linux coverage, dominated by bundled DLLs (`Qt5Widgets.dll`: 1,679; `Qt5Core.dll`: 961; `Qt5Gui.dll`: 418; `python38.dll`: 158; `Qt5Network.dll`: 50; `renderdoc.dll`: 47; `shiboken2.dll`: 6; `Qt5Svg.dll`: 5) plus 8 `MSVCP140.dll` wide locale symbols (`?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z`, `?id@?$collate@_W@std@@2V0locale@2@A`, `?id@?$ctype@_W@std@@2V0locale@2@A`, `?is@?$ctype@_W@std@@QEBA_NF_W@Z`, `?tolower@?$ctype@_W@std@@QEBA_W_W@Z`, `?tolower@?$ctype@_W@std@@QEBAPEB_WPEA_WPEB_W@Z`, `_Wcscoll`, `_Wcsxfrm`).
- `renderdoccmd.exe capture --help` exited with `3765269347` (`0xe06d7363`) via `CxxThrowException` because `hle_vcrt_cxx_throw_exception` terminates immediately rather than dispatching through SEH handlers. In `rd_capture___help.json`, `renderdoc.dll` had already initialized its Win32, D3D11, D3D9, AMD, NVAPI, D3D12, DXGI, EGL, OpenGL, WGL, and Vulkan hooks before the exception fired.
- `renderdoccmd.exe convert --help` exited `0` with empty stdout.
- `conpty_linux::parse_win32_command_line` in `crates/al-hle/src/win64_os_ext/conpty_linux.rs` still retains `MAX_CONPTY_ARGS = 1024` (outside Entry #688's strict file scope).

## Live Run Results (`al-run --exec <exe> --no-gpu`)

### `zig.exe` `0.17.1` (`zig cc`) and Freshly Linked `hello_c.exe`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cc -c fixtures/tiny.c -o out/tiny.obj` | `0` (`crt_exit`) | `1,112` / `0` | `0` | `8,717.61 ms` | Emitted `out/tiny.obj` (`10,081` B, COFF `0x8664`, 9 sections, 23 symbols) |
| `cc -c fixtures/mingw_getsp.S -o out/getsp.obj` | `0` (`crt_exit`) | `1,118` / `0` | `0` | `37,177.70 ms` | Emitted `out/getsp.obj` (`324` B, COFF `0x8664`, 3 sections, 9 symbols) |
| `cc fixtures/hello_c.c -o out/hello_c.exe` | `0` (`crt_exit`) | 470/470 children `0` / `0` | `0` | `880 s` | Linked `out/hello_c.exe` (`839,680` B, PE32+ x64, 102/102 imports resolved) |
| `out/hello_c.exe` (freshly linked output) | `0` (`crt_exit`) | `5` / `0` | `0` | `266.05 ms` | Printed `ZIGCC688 fib(20)=6765 sum=51 fnv1a=0x7159b0dd` |

### `renderdoccmd.exe` `1.47` (C++ MSVC, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `8,078` / `0` | `0` | `3,160.51 ms` | `renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd` |
| `version` | `0` (`crt_exit`) | `8,080` / `0` | `0` | `3,997.61 ms` | `renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd` |
| `--help` | `0` (`crt_exit`) | `8,690` / `0` | `0` | `5,202.16 ms` | Printed full CLI command usage table |
| `help convert` | `0` (`crt_exit`) | `8,686` / `0` | `0` | `663.11 ms` | Printed CLI command usage table |
| `help capture` | `0` (`crt_exit`) | `8,685` / `0` | `0` | `721.69 ms` | Printed CLI command usage table |
| `help thumb` | `0` (`crt_exit`) | `8,684` / `0` | `0` | `1,296.80 ms` | Printed CLI command usage table |
| `convert --help` | `0` (`crt_exit`) | `9,785` / `0` | `0` | `2,060.00 ms` | Clean exit `0` (empty stdout) |
| `vulkanlayer --explain` | `0` (`crt_exit`) | `8,160` / `0` | `0` | `6,216.69 ms` | Reported `T:\renderdoc.json` and `T:\x86\renderdoc.json` unregistered |
| `capture --help` | `3765269347` (`CxxThrowException`) | `8,153` / `0` | `0` | `883.79 ms` | Loaded `renderdoc.dll` and registered hooks; terminal `CxxThrowException` (`0xe06d7363`) |

## Fixture & Output SHA-256 Hashes

- `fixtures/hello_c.c` (`860` B): `c2123bf582df1917b65e1aa8f6ba47a526971b15bd4f7e706bf7a7c34beff77f`
- `fixtures/tiny.c` (`46` B): `d7bd43ef97de53049a0172b4c1da634b2514c8128e0980a2a3ed5a5bf682c5ea`
- `fixtures/mingw_getsp.S` (`735` B): `9bcf572e11f9c5993c22cae7e9a10cf9ae779caf188ba2a84f80206098bf9093`
- `out/tiny.obj` (`10,081` B): `ea22208d0c8d8f46457f34d803651edec74854b1215c7eea8c551529f120d79f`
- `out/getsp.obj` (`324` B): `8ae3d09c6ced2622424e6b5c0b6af0c07de15f6fbe353993a811a95ef39f1598`
- `out/hello_c.exe` (`839,680` B): `143b1c2770bbbc5e7ea63a58c0bc60a1b3332a1110da0f97a986d3d05c9da889`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT incremental hard-link notices, `12.62s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings, `18.46s`).
  - `cargo test -p al-runtime --lib entry688_ -- --nocapture`: passed (`3 passed; 0 failed; 0.29s`).
  - `cargo test -p al-runtime --lib -- --test-threads=1 -q`: passed (`279 passed; 0 failed; 2 ignored; 24.58s`).
  - Clean post-cleanup `al-run` smoke:
    - `out/hello_c.exe`: `exit_code=0`, `hle_errors=0`, `wx_violations=0`, `123.35 ms`, printed `ZIGCC688 fib(20)=6765 sum=51 fnv1a=0x7159b0dd`.
    - `renderdoccmd.exe --version`: `exit_code=0`, `hle_errors=0`, `wx_violations=0`, `566.72 ms`, printed `renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd`.
  - `cargo run -p xtask -- policy`: `PASS (1310 files scanned under /mnt/d/AnotherLayer-wt-688)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-688)`.
