# Entry #923: M12 Batch 50 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry923-m12-batch50`
**Milestone:** M12 (App Compatibility)

## Summary

This entry marks the **50th M12 real-app compatibility batch**. It adds **3 new documented Win64 OS exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch50.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`), along with a small read-only `has_rm_session` helper on `CliBatchState` in `crates/al-hle/src/win64_os_ext/cli_batch_ext.rs` so Restart Manager shutdown and restart calls share the existing sandboxed session map.

It live-verifies **7 strictly permissive (BSD-2-Clause / MIT / Apache-2.0)** official, unmodified Windows x64 open-source releases (**28 PE64 `.exe` targets executed**, zero overlap with Batches 1-49, unpacked strictly inside `/tmp/al_batch50/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C++ (Clang 22.1.8 MSVC ABI and native Win32) and Go suites. Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `hasherezade/mal_unpack` `1.0` (`BSD-2-Clause`, C++ Win32 dynamic unpacker `mal_unpack.exe`):
   - **Unlocked all 3 missing Win64 OS imports** (`ntdll.dll!NtSetInformationProcess`, `RstrtMgr.DLL!RmRestart`, and `RstrtMgr.DLL!RmShutdown`), moving static import coverage from `173/176` (`unresolved=3`) to `176/176` (`unresolved=0`).
   - `mal_unpack.exe /?`: printed full header (`MalUnpack v.1.0.0 (x64)`, `Built on: Sep 13 2025`, `using: PE-sieve v.0.4.1.1`) and complete CLI flag reference (`2,490` relocs, `3,541` SEH entries, `1,520` HLE calls, `dyn_load=5`, `dyn_proc=54`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `57.34ms`).
   - `mal_unpack.exe` (no args): printed full usage manual (`1,560` HLE calls, `dyn_load=6`, `dyn_proc=55`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `59.61ms`).
2. `ggml-org/llama.cpp` `b13880` (`MIT`, C++ Clang 22.1.8 MSVC ABI CPU inference suite; 14 `.exe` targets tested):
   - Dynamically loads real sibling MSVC-ABI DLLs (`llama-common.dll`, `llama.dll`, `mtmd.dll`, `ggml-base.dll`, `ggml-rpc.dll`, `ggml-cpu-alderlake.dll`) straight from the unpacked directory on Linux. (The `unresolved` count in loader stats reflects sibling DLL exports loaded alongside the exe, not missing Win64 OS APIs.)
   - **11 executables printed exact version/help output with `exit_code=0 (crt_exit)` or `ExitProcess`**:
     - `llama.exe --help`: printed full command list (`serve`, `cli`, `download`, `service`, `version`, `licenses`, `help`) (`6,526` relocs, `8,881` SEH entries, `9,741` HLE calls, `msvcp140.dll=35`, `ws2_32.dll=7`, `hle_errors=0`, `exit_code=0`, `795.35ms`).
     - `llama.exe version`: printed `version: 1.3.0-dev (build 13880, commit 2836c22f3)` and `built with Clang 22.1.8 for Windows x86_64` (`9,733` HLE calls, `hle_errors=0`, `exit_code=0`, `692.46ms`).
     - `llama-cli.exe --version`: printed exact version string (`30,496` HLE calls, `msvcp140.dll=2164`, `ws2_32.dll=5`, `hle_errors=0`, `exit_code=0`, `517.63ms`).
     - `llama-completion.exe --version`: printed exact version string (`exit_code=0`, `crt_exit`, `wx_violations=0`).
     - `llama-batched-bench.exe --version`: printed exact version string (`exit_code=0`, `crt_exit`, `wx_violations=0`).
     - `llama-tokenize.exe --version`: printed exact version string (`28,463` HLE calls, `msvcp140.dll=2147`, `hle_errors=0`, `exit_code=0`, `316.56ms`).
     - `llama-imatrix.exe --version`: printed exact version string (`30,036` HLE calls, `msvcp140.dll=2143`, `hle_errors=0`, `exit_code=0`, `2,303.26ms`).
     - `llama-tts.exe --version`: printed exact version string (`31,237` HLE calls, `msvcp140.dll=2143`, `hle_errors=0`, `exit_code=0`, `2,348.59ms`).
     - `llama-perplexity.exe --version`: printed exact version string (`exit_code=0`, `crt_exit`, `wx_violations=0`).
     - `llama-fit-params.exe --version`: printed exact version string (`exit_code=0`, `crt_exit`, `wx_violations=0`).
     - `llama-gguf-split.exe --help` and `--version`: printed full GGUF split/merge CLI manual (`11,223` HLE calls, `hle_errors=0`, `exit_code=0`, `196.08ms`) and exact version string (`11,209` HLE calls, `exit_code=0`, `196.44ms`).
     - `llama-connect.exe --help` and `--license`: `144/144` imports (`unresolved=0`), printed full WebRTC share CLI manual (`74` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `154.65ms`) and MIT license header.
   - `llama-quantize.exe --help`: printed the full quantization table (`Q8_0`, `F16`, `BF16`, `F32`, `COPY`, etc., `12,127` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `266.07ms`).
   - `llama-server.exe --version`: printed `version: 1.3.0-dev (build 13880, commit 2836c22f3)` and `built with Clang 22.1.8 for Windows x86_64` before hitting the timeout (see Follow-Up Findings).
3. `richardlehane/siegfried` `v1.11.9` (`Apache-2.0`, Go PRONOM file-format signature identifier `sf.exe`):
   - `sf.exe -version`: printed `siegfried 1.11.9` and bundled `DROID_SignatureFile_V125.xml` (`48/48`, `unresolved=0`, `998` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `129.07ms`).
   - `sf.exe /tmp/al_batch50/work/test.png /tmp/al_batch50/work/test.txt /tmp/al_batch50/work/test.pdf`: performed real PRONOM binary and text signature matching across 3 files, accurately identifying `Image (Raster)` (PNG byte match), `x-fmt/111` `Plain Text File`, and `fmt/18` `Acrobat PDF 1.4 - Portable Document Format` (`5,756` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `256.10ms`).
4. `nsqio/nsq` `v1.3.0` (`MIT`, Go distributed messaging suite; all 9 `.exe` targets verified with `unresolved=0`):
   - `nsqd.exe --version`: `nsqd v1.3.0 (built w/go1.21.5)` (`47/47`, `292` HLE calls, `hle_errors=0`, `exit_code=0`, `91.56ms`).
   - `nsqlookupd.exe --version`: `nsqlookupd v1.3.0 (built w/go1.21.5)` (`47/47`, `270` HLE calls, `hle_errors=0`, `exit_code=0`, `86.27ms`).
   - `nsqadmin.exe --version`: `nsqadmin v1.3.0 (built w/go1.21.5)` (`45/45`, `34,399` relocs, `exit_code=0`).
   - `nsq_stat.exe --version`: `nsq_stat v1.3.0` (`45/45`, `exit_code=0`).
   - `nsq_tail.exe --version`: `nsq_tail v1.3.0` (`45/45`, `exit_code=0`).
   - `nsq_to_file.exe --version`: `nsq_to_file v1.3.0` (`45/45`, `exit_code=0`).
   - `nsq_to_http.exe --version`: `nsq_to_http v1.3.0` (`45/45`, `exit_code=0`).
   - `nsq_to_nsq.exe --version`: `nsq_to_nsq v1.3.0` (`45/45`, `exit_code=0`).
   - `to_nsq.exe --version`: printed Go flag usage (`45/45`, `exit_code=2`, `ExitProcess`).
5. `notaryproject/notation` `v1.3.2` (`Apache-2.0`, Go artifact signer `notation.exe`):
   - `notation.exe version`: printed `Version: 1.3.2`, `Go version: go1.23.8`, `Git commit: 001cc919603c1dc16c6aad387c94b4209cb9c901` (`46/46`, `unresolved=0`, `400` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `111.43ms`).
   - `notation.exe --help`: printed full command manual (`362` HLE calls, `hle_errors=0`, `exit_code=0`, `107.30ms`).
6. `superfly/flyctl` `v0.5.46` (`Apache-2.0`, Go cloud CLI `flyctl.exe`):
   - `flyctl.exe version`: printed `flyctl.exe v0.5.46 windows/amd64 Commit: 975b402e0df723a482a2df671c402c37ccf8b395` (`48/48`, `unresolved=0`, `417,876` relocs, `70,361` SEH entries, `2,427` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `911.66ms`).
   - `flyctl.exe --help`: printed full usage manual (`2,122` HLE calls, `hle_errors=0`, `exit_code=0`, `823.82ms`).
7. `argoproj/argo-rollouts` `v1.11.0` (`Apache-2.0`, Go Kubernetes progressive delivery CLI):
   - `kubectl-argo-rollouts-windows-amd64.exe version --short`: printed `kubectl-argo-rollouts: v1.11.0+4087e5c` (`48/48`, `unresolved=0`, `384,164` relocs, `92,719` SEH entries, `2,301` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `832.80ms`).
   - `--help`: printed full command reference (`2,474` HLE calls, `hle_errors=0`, `exit_code=0`, `866.03ms`).

### Skipped Archives During Intake

- `nginx-1.28.3.zip` (`BSD-2-Clause`, `2,743,427` B, SHA-256 `aad7bf75d669ece7671688bfdf35f1093d6a30d2e62469405f4d55d8d82d5fd3`): deleted immediately during intake because the official Windows archive ships a 32-bit `PE32(x86)` binary (`nginx.exe`, `6,560,256` B), not Win64 PE64.
- `xelfviewer_win64_portable_0.05.zip` (`MIT` app, `13,614,695` B, SHA-256 `9689f37b881d185177f10503368b5d0324ca06ea51204d3a27cf586de8c976fd`): deleted immediately during intake because the portable bundle ships LGPL `Qt5Core.dll`, `Qt5Gui.dll`, `Qt5Widgets.dll`, `Qt5OpenGL.dll`, `Qt5Sql.dll`, and `Qt5Svg.dll`.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch50.rs`)

Implemented **3 documented Win64 exports** (pure Rust `std`, zero external crates, zero host process-policy mutation, host process shutdown, or host restart escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ntdll.dll` (1):** `NtSetInformationProcess` (validates non-null `ProcessHandle` with `NTSTATUS_INVALID_HANDLE`, validates `ProcessInformation` when `ProcessInformationLength > 0` with `NTSTATUS_INVALID_PARAMETER`, and returns sandboxed `STATUS_ACCESS_DENIED` without mutating host process policy).
- **`rstrtmgr.dll` (2):** `RmRestart` and `RmShutdown` (both check `default_os_ext().cli_batch_ext.has_rm_session(dwSessionHandle)` and return `ERROR_INVALID_HANDLE` for unknown/closed sessions, validate documented Win32 flag masks with `ERROR_BAD_ARGUMENTS`, and return `ERROR_SUCCESS` under the sandbox with no host processes tracked, terminated, or restarted).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`ggml-org/llama.cpp` `--help` formatting timeout:** Eleven `llama.cpp` executables complete `--version` cleanly with `exit_code=0`, and `llama.exe --help`, `llama-gguf-split.exe --help`, `llama-connect.exe --help`, and `llama-quantize.exe --help` all finish rapidly, while `llama-cli.exe --help` (and companion wrappers sharing `common_params_print_usage`) pause right after printing `----- common params -----`. `llama-server.exe --version` prints both version lines before hanging at teardown, and `llama-bench.exe` prints both loaded backends (`ggml-rpc.dll`, `ggml-cpu-alderlake.dll`) before hanging. Profiling where `common_params_print_usage` stalls (console query or ANSI output loop) should unlock full `--help` output across the entire suite.
2. **`mal_unpack.exe` Linux `--inspect-only` note:** Runtime execution under `al-run --exec` resolves `176/176` (`unresolved=0`) and exits cleanly in `57.34ms`, while `--inspect-only` still flags `KERNEL32.dll!VirtualProtectEx` as a Linux HLE sample gap (outside the missing imports blocking launch).

## Official Archives, Binaries, and Verified Test Artifacts

All downloads and test artifacts lived strictly inside `/tmp/al_batch50/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `mal_unpack64.zip` | 599,801 | `2ff766297c088e6a24b2ff9d92a11fc7585fe8c8444668161cd1e9875fb373a1` | BSD-2-Clause |
| `llama-b13880-bin-win-cpu-x64.zip` | 27,845,554 | `7e68d505477f6389defca1a1108e3e2c513cdbce4ac6589070062e284c3c24f0` | MIT |
| `siegfried_1-11-9_win64_static.zip` | 7,407,994 | `9b30d4e6ab9517e2e20f3d0b952e3f816899ecfe264c8bb3a7c9dab56b2d8b75` | Apache-2.0 |
| `nsq-1.3.0.windows-amd64.go1.21.5.tar.gz` | 23,635,843 | `5c61e44bc0bb9b978e30fed1d5c739449c2a432dd749f2539836b7f2e15cc86b` | MIT |
| `notation_1.3.2_windows_amd64.zip` | 3,661,098 | `014f25a530eee17520c8e1eb7380e4bd02ff6fc04479a07a890954e3b7ddfdc7` | Apache-2.0 |
| `flyctl_0.5.46_Windows_x86_64.zip` | 55,476,966 | `2e69e6f32f1c7ffe5ceedcf6ba04e674e50f1cfa72c78e1cc8819bf184836e12` | Apache-2.0 |
| `kubectl-argo-rollouts-windows-amd64.exe` | 146,577,920 | `e604aca64cd8b14bfb3ec16aeed0f55818d65db1161bb91caceb3857cd614910` | Apache-2.0 |

### Extracted Binaries and Verified Test Artifacts

- `mal_unpack/mal_unpack.exe` (`1,489,408` B): `f8af0bcdc0e5c5918e83dced65c2e87d6c0aa884fa94ebbea1c8a960bbdc658c`
- `llama/llama.exe` (`3,544,064` B): `4006b8130f0d68e9f185570110e30b89f8ac2bf514e743761a93168b714a9c97`
- `llama/llama-cli.exe` (`9,728` B): `e6579e7658240a942836c6e5a89a46f36ceb08ef4e0db9817a210e1c7e41f878`
- `llama/llama-completion.exe` (`10,240` B): `447ed4448cad7198d60213d4b672d37c346ebcba6884dec9474b7279a899afe3`
- `llama/llama-server.exe` (`10,240` B): `128cb7e70209b5f335686fce551e21197f1f22ee85c9e483c382b8133c7b206a`
- `llama/llama-bench.exe` (`9,728` B): `2c52ba3bc903d441ea827a43f5ecb96a9d5f77594c214a3b92caa715edcb671f`
- `llama/llama-batched-bench.exe` (`10,240` B): `f662203b2d536ec4470536e2adaca50015f97deede8df7b2282dbccec9dfc6bb`
- `llama/llama-quantize.exe` (`10,240` B): `864bdfc33fc306ea294efc4e23bebefccb20cb8dd1fd6050dd909c06106cd901`
- `llama/llama-tokenize.exe` (`60,928` B): `e24961cb6e405f5db22181ae0a9f1ea0d20ca1fbc396e8c5cc443dd7f281a09c`
- `llama/llama-imatrix.exe` (`339,456` B): `fd4e16838a654fd44e1426aca24536e4a6fd2e336ad3daaaf7389b5dbf95300c`
- `llama/llama-tts.exe` (`50,176` B): `4975d55b34b9f7c0243d084e8dbe82050e9b7982631eb4fb68d5bb50ec93065c`
- `llama/llama-perplexity.exe` (`10,240` B): `2d251aeb92bdf8b77f8e43882bb7500b74d91703491a92c79c100689fdaeb087`
- `llama/llama-fit-params.exe` (`10,240` B): `9011d5a92a61d7f7e900cfb4e26e7bbe1a806d5b1d43395abfeda95492e4289b`
- `llama/llama-gguf-split.exe` (`61,952` B): `d6e1c6e659c31fd8ae520fcc98a9ebef6f2a0e2e5d9832bb706495d35844e7c0`
- `llama/llama-connect.exe` (`11,804,160` B): `b3d08d4e2fdc4e27722903bf7716c47b2caad6fa9790d211f172acaf0055a82b`
- `siegfried/sf.exe` (`13,455,360` B): `123943f73d483b503fbc80f84295a4b2e9be0360d54886c5599fd78a5e8e0d36`
- `nsq/bin/nsq_stat.exe` (`5,341,184` B): `79f2c56648332eb37184e66f7b88927d1b6037a90c4c077d9bee7da7146b74e9`
- `nsq/bin/nsq_tail.exe` (`5,680,640` B): `da91807fd5c8115eb023e273ae1c03e64d3701d87b8c8d57acbb6bb896028c80`
- `nsq/bin/nsq_to_file.exe` (`5,790,720` B): `ff397e1b82b6d46989d6e5117b59162b94673aa3ad87437de290e43a8864e6f4`
- `nsq/bin/nsq_to_http.exe` (`5,734,912` B): `55195789a4ab38983ee64643d9bdd4ca3ac38688faabd273e8106f691af2b982`
- `nsq/bin/nsq_to_nsq.exe` (`5,756,416` B): `f77b8f7dad8a50506b9856db7db5223fcd485c85253195cc59b0135484f84e61`
- `nsq/bin/nsqadmin.exe` (`9,550,848` B): `3a7b5994663794e9423f3a7c8dea6c934b9f443968e28c13a2c952dc8f405d5e`
- `nsq/bin/nsqd.exe` (`7,311,360` B): `da34c4589864e443bfe3d97fd48fecc1d88dd5c649bfaf63c62ab01dd7357cbd`
- `nsq/bin/nsqlookupd.exe` (`6,215,168` B): `9ff9ca98e50bc51e66159c476d65ab1f0097ce4839d50f0b1c1fad3677ad665d`
- `nsq/bin/to_nsq.exe` (`4,856,832` B): `3a507f0181ba5cb003c8c62e575f90b6dccb2526287272d6e10eb5fe2211b103`
- `notation/notation.exe` (`8,731,648` B): `bc1de58a6c76671a9e7382b267c37b9faad28dac37185cd76f5509e74470a43b`
- `flyctl/flyctl.exe` (`116,370,944` B): `557271b5bcd87dea923d68af12d3265d1a9ff4f80ef3883a42ad21e40e6d4729`
- `argo_rollouts/kubectl-argo-rollouts-windows-amd64.exe` (`146,577,920` B): `e604aca64cd8b14bfb3ec16aeed0f55818d65db1161bb91caceb3857cd614910`
- `work/test.png` (input `75` B, identified by `sf.exe` as `Image (Raster)`): `280009d2c49f0ce5a64a05693bb90bad56bfd982354d296742d46177820fe2ea`
- `work/test.txt` (input `29` B, identified by `sf.exe` as `x-fmt/111` Plain Text File): `c859af305d0725f0435525fd921d468782772b2dec7ad7e79f1ef8fc77fd6d3e`
- `work/test.pdf` (input `51` B, identified by `sf.exe` as `fmt/18` Acrobat PDF 1.4): `eadef7418e14af08d4dab416d408d94121199f49e60eed1caa7a6bec3b16ebe0`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 00s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch50`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`45.80s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2226` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch50` removed inside WSL and verified absent (`CLEANUP_OK`).
