# Entry #811: M12 Batch 23 Real Win64 C, C++, Odin, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry811-m12-batch23-real-cpp-go-zig-win32-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified twelve official, unmodified, permissive-licensed Windows x64 open-source releases (kept strictly in `/tmp/al-batch23/` in WSL and never committed) spanning human-written C, C++, Odin/LLVM, and Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`VirusTotal/yara` `v4.6.0`** (BSD-3-Clause, C MSVC): `yara64.exe`, `yarac64.exe`
2. **`ggml-org/llama.cpp` `b13681`** (MIT, C++ Clang/MSVC): `llama-cli.exe`, `llama-completion.exe`, `llama-gguf-split.exe`, `llama-quantize.exe`, `llama-connect.exe` (plus dynamic loading audit across 12 companion DLLs including `ggml-base.dll`, `ggml.dll`, `llama.dll`)
3. **`dbry/WavPack` `5.9.0`** (BSD-3-Clause, C MSVC): `wavpack.exe`, `wvunpack.exe`, `wvgain.exe`, `wvtag.exe`
4. **`wasm3/wasm3` `v0.9.1-beta.1`** (MIT, C Clang): `wasm3.exe`
5. **`meta/hermes` `v0.13.0`** (MIT, C++ MSVC): `hermesc.exe`, `hbcdump.exe` (plus import audit of `hermes.exe` and `hvm.exe`)
6. **`odin-lang/Odin` `dev-2026-12`** (Zlib, Odin/C++): `odin.exe` (plus `LLVM-C.dll`, `lld-link.exe`, and `radlink.exe` audited at `100.0%` coverage)
7. **`prometheus/prometheus` `v3.17.0`** (Apache-2.0, Go): `promtool.exe`, `prometheus.exe`
8. **`bufbuild/buf` `v1.76.0`** (Apache-2.0, Go): `buf.exe`
9. **`rhysd/actionlint` `v1.7.12`** (MIT, Go): `actionlint.exe`
10. **`vale-cli/vale` `v3.33.1`** (MIT, Go): `vale.exe`
11. **`anchore/syft` `v1.58.0`** (Apache-2.0, Go): `syft.exe`
12. **`google/yamlfmt` `v0.21.0`** (Apache-2.0, Go): `yamlfmt.exe`

All twelve suites are new to the M12 batch compatibility sweep (checked against all prior `docs/devlog/entries/07*` and `08*` entries). `zls`, `yq`, and `minify` were skipped because they appeared in earlier entries.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch23.rs`)

Implemented **31 missing Win64 exports** (zero duplicates with earlier batches), unlocking both **VirusTotal YARA** (`yara64.exe` and `yarac64.exe` -> `unresolved=0`) and **llama.cpp** (`llama-cli.exe`, `llama-completion.exe`, `llama-gguf-split.exe`, `llama-quantize.exe`, and their core DLL chain):

- **VirusTotal YARA (`yara64.exe` / `yarac64.exe`, 2 exports):**
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-filesystem-l1-1-0.dll`): `_waccess_s` (delegates to `cli_batch3_ext::hle_crt_waccess`, returning `errno` on failure per MSVC contract)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`): `_filelength` (delegates to `godot_msvcrt_gdi_final::hle_crt_fstat`)
- **`llama.cpp` CRT and VCRuntime (5 exports):**
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`): `erfcf` (pure-Rust `f64` piecewise series / continued-fraction implementation rounded to `f32`, matching IEEE-754 special values)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-runtime-l1-1-0.dll`): `_get_terminate` (reuses `human_cpp_batch12::current_terminate_handler`)
  - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-time-l1-1-0.dll`): `_W_Getdays`, `_W_Getmonths` (CRT-allocated UTF-16 day and month tables)
  - `vcruntime140.dll` / `vcruntime140_1.dll`: `__std_type_info_hash` (MSVC FNV-1a 64-bit hash over `_DecoratedName + 1`)
- **`llama.cpp` `msvcp140.dll` (24 exports):**
  - `?exceptions@ios_base@std@@QEAAXH@Z`, `??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z`
  - `?GetCurrentThreadId@platform@details@Concurrency@@YAJXZ`, `?_Schedule_chore@details@Concurrency@@YAHPEAU_Threadpool_chore@12@@Z`, `?_Release_chore@details@Concurrency@@YAXPEAU_Threadpool_chore@12@@Z`
  - `??0task_continuation_context@Concurrency@@AEAA@XZ`, `?ReportUnhandledError@_ExceptionHolder@details@Concurrency@@AEAAXXZ`, `?_CallInContext@_ContextCallback@details@Concurrency@@QEBAXV?$function@$$A6AXXZ@std@@_N@Z`, `?_Capture@_ContextCallback@details@Concurrency@@AEAAXXZ`, `?_Reset@_ContextCallback@details@Concurrency@@AEAAXXZ`
  - `?_LogCancelTask@_TaskEventLogger@details@Concurrency@@QEAAXXZ`, `?_LogScheduleTask@_TaskEventLogger@details@Concurrency@@QEAAX_N@Z`, `?_LogTaskCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`, `?_LogTaskExecutionCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`, `?_LogWorkItemCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`, `?_LogWorkItemStarted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`, `?_ReportUnobservedException@details@Concurrency@@YAXXZ`
  - `?wcin@std@@3V?$basic_istream@_WU?$char_traits@_W@std@@@1@A` (static `basic_istream<wchar_t>` returning `WEOF`)
  - `?id@?$time_get@...`, `?id@?$time_put@...`, `?_Getcat@?$time_get@...`, `?_Getcat@?$time_put@...`, `?get@?$time_get@...`, `?put@?$time_put@...` (formats `%Y`, `%y`, `%m`, `%d`, `%H`, `%I`, `%M`, `%S`, `%p`, `%a`, `%b`, `%h`, `%F`, `%T`, and `%%` into the output streambuf iterator)

Also added `pub(crate) fn current_terminate_handler() -> *const c_void` in `crates/al-hle/src/win64_os_ext/human_cpp_batch12.rs` and wired `human_cpp_batch23` into `ucrtbase.dll`/`msvcrt.dll`, `vcruntime140.dll`/`vcruntime140_1.dll`, `msvcp140.dll`, and the wildcard `classify_export` fallback arm in `crates/al-hle/src/win64_os_ext/mod.rs`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/tmp/al-batch23/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `VirusTotal/yara` `v4.6.0` (BSD-3-Clause, C MSVC)
- Imports after batch 23: `yara64.exe` `219/219` (`hle=29`, `host=182`, `unresolved=0`); `yarac64.exe` `193/193` (`hle=27`, `host=159`, `unresolved=0`).
- `yara64.exe --version`: printed `4.6.0` (`exit_code=0`, `hle_calls=23`, `wall=125.40ms`).
- `yarac64.exe sample.yar sample.yarc`: compiled rules into `sample.yarc` (`5,468` B, `exit_code=0`, `hle_calls=467`, `wall=164.10ms`).
- `yara64.exe -m -s sample.yar haystack.txt`: matched `Batch23Hit [author="anotherlayer",score =42] haystack.txt`, `0x6:$a: ANOTHERLAYER_MARKER_23`, `0x22:$b: batch23` (`exit_code=0`, `hle_calls=709`, `wall=1360.84ms`).
- `yara64.exe -C -m sample.yarc haystack.txt`: loaded compiled `sample.yarc` and matched `Batch23Hit [author="anotherlayer",score =42] haystack.txt` (`exit_code=0`, `hle_calls=328`, `wall=1790.42ms`).

### 2. `ggml-org/llama.cpp` `b13681` (MIT, C++ Clang/MSVC)
- `llama-cli.exe --version`: dynamically loaded 12 side-by-side DLLs, ran `27,760` HLE calls (`msvcp140.dll=2160`, `ucrtbase.dll=424`, `hle_errors=0`, `wall=2628.82ms`), printed `version: 1.2.0-dev (build 13681, commit 1d113fe07)` and `built with Clang 22.1.8 for Windows x86_64` (`exit_code=0`).
- `llama-completion.exe --version`: ran `30,109` HLE calls (`msvcp140.dll=2143`, `hle_errors=0`, `wall=2605.79ms`), printed `version: 1.2.0-dev (build 13681, commit 1d113fe07)` (`exit_code=0`).
- `llama-gguf-split.exe --help`: printed full split/merge usage (`exit_code=0`, `hle_calls=11119`, `wall=1430.83ms`).
- `llama-gguf-split.exe --split --split-max-tensors 1 --dry-run tiny.gguf split_out.gguf`: planned 2 shards (`exit_code=0`, `hle_calls=11292`, `wall=517.97ms`).
- `llama-gguf-split.exe --split --split-max-tensors 1 tiny.gguf split_out.gguf`: wrote `split_out.gguf-00001-of-00002.gguf` (`288` B) and `split_out.gguf-00002-of-00002.gguf` (`224` B) (`exit_code=0`, `hle_calls=11474`, `wall=273.55ms`).
- `llama-gguf-split.exe --merge split_out.gguf-00001-of-00002.gguf merged.gguf`: merged both shards into `merged.gguf` (`704` B, `exit_code=0`, `hle_calls=11776`, `msvcp140.dll=400`, `wall=251.47ms`).
- `llama-quantize.exe --help`: printed full quantization options (`exit_code=1`, expected for `--help`).
- `llama-connect.exe --help`: `144/144` covered (`unresolved=0`), printed full WebRTC P2P usage (`exit_code=0`, `hle_calls=74`, `wall=382.70ms`).

### 3. `dbry/WavPack` `5.9.0` (BSD-3-Clause, C MSVC)
- Imports: `wavpack.exe` `128/128`, `wvunpack.exe` `124/124`, `wvgain.exe` `122/122`, `wvtag.exe` `121/121` (all `unresolved=0`).
- `wavpack.exe --version`: printed `wavpack 5.9.0` / `libwavpack 5.9.0` (`exit_code=0`, `hle_calls=17`, `wall=153.51ms`).
- `wavpack.exe -y -q tone.wav -o tone.wv`: compressed 44.1 kHz 16-bit mono sine wave (`8,864` B) to `tone.wv` (`2,672` B, `exit_code=0`, `hle_calls=134`, `wall=477.72ms`).
- `wvunpack.exe -v tone.wv`: printed `verified tone.wv in 0.01 secs (lossless, 69.71%)` (`exit_code=0`, `hle_calls=90`, `wall=176.40ms`).
- `wvunpack.exe -y -q tone.wv -o tone_dec.wav`: decoded `tone_dec.wav` (`8,864` B), matching `tone.wav` byte-for-byte (`exit_code=0`, `hle_calls=114`, `wall=143.36ms`).
- `wvgain.exe --help` (`exit_code=1`, expected) and `wvtag.exe --help` (`exit_code=0`) both rendered full CLI documentation.

### 4. `wasm3/wasm3` `v0.9.1-beta.1` (MIT, C Clang)
- Imports: `322/322` across 21 DLLs (`unresolved=0`).
- `--version`: printed `Wasm3 v0.9.1-beta.1 on x86_64` (`exit_code=0`, `hle_calls=16`, `wall=158.37ms`).
- `--func add add.wasm 19 23`: executed `add(19, 23)` and printed `Result: 42` (`exit_code=0`, `hle_calls=150`, `wall=1335.15ms`).

### 5. `meta/hermes` `v0.13.0` (MIT, C++ MSVC)
- Imports: `hermesc.exe` `226/226` (`unresolved=0`); `hbcdump.exe` `221/221` (`unresolved=0`).
- `hermesc.exe --version`: printed `Hermes release version: 0.12.0` and `HBC bytecode version: 96` (`exit_code=0`, `hle_calls=229`, `wall=164.35ms`).
- `hermesc.exe -emit-binary -out hello.hbc hello.js`: compiled `hello.js` to `hello.hbc` (`533` B, `exit_code=0`, `hle_calls=2052`, `wall=310.15ms`).
- `hbcdump.exe -pretty-disassemble hello.hbc`: opened `hello.hbc` and entered interactive prompt cleanly (`exit_code=0`, `hle_calls=202`, `wall=58.19ms`).

### 6. `odin-lang/Odin` `dev-2026-12` (Zlib, Odin/C++)
- Imports: side-by-side `LLVM-C.dll` `174/174`, `lld-link.exe` `201/201`, and `radlink.exe` `133/133` all inspect `100.0%` covered (`unresolved=0`).
- `odin.exe version`: printed `version dev-2026-12-nightly:709b1cf` (`exit_code=0`, `hle_calls=273`, `wall=742.31ms`).
- `odin.exe root`: printed `T:\` (`exit_code=0`, `hle_calls=264`, `wall=759.93ms`).
- `odin.exe check odin_pkg -no-entry-point`: parsed and type-checked `odin_pkg/main.odin` (`exit_code=0`, `hle_calls=208236`, `hle_errors=0`, `wall=1270.41ms`).

### 7. `prometheus/prometheus` `v3.17.0` (Apache-2.0, Go)
- Imports: `promtool.exe` `50/50` (`unresolved=0`, `438,732` relocs); `prometheus.exe` `50/50` (`unresolved=0`, `525,032` relocs).
- `promtool.exe --version` and `prometheus.exe --version`: both printed `version 3.17.0` (`go1.27.4`, `windows/amd64`, `exit_code=0`).
- `promtool.exe check config prom.yml`: printed `SUCCESS: 1 rule files found`, `SUCCESS: prom.yml is valid prometheus config file syntax`, `SUCCESS: 1 rules found` (`exit_code=0`, `hle_calls=2674`, `wall=1051.44ms`).
- `promtool.exe check rules rules.yml`: printed `SUCCESS: 1 rules found` (`exit_code=0`, `hle_calls=2660`, `wall=1030.09ms`).
- `promtool.exe promql format --experimental "sum(rate(http_requests_total[5m])) by (job)"`: printed `sum by (job) (rate(http_requests_total[5m]))` (`exit_code=0`, `hle_calls=2884`).

### 8. `bufbuild/buf` `v1.76.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `256,204` relocs).
- `--version`: printed `1.76.0` (`exit_code=0`, `hle_calls=1283`, `wall=653.60ms`).
- `lint buf_proj`: caught real `PACKAGE_DIRECTORY_MATCH` violation (`buf_proj\demo.proto:2:1:Files with package "demo.v1" must be within a directory "demo\v1"...`, expected `exit_code=100`, `hle_calls=2407`, `wall=704.34ms`).
- `build buf_proj -o buf_desc.bin`: emitted binary FileDescriptorSet `buf_desc.bin` (`383` B, `exit_code=0`, `hle_calls=1458`, `wall=658.11ms`).
- `format -d buf_proj`: exited `0` (`hle_calls=1183`, `wall=633.15ms`).

### 9. `rhysd/actionlint` `v1.7.12` (MIT, Go)
- Imports: `47/47` (`unresolved=0`).
- `-version`: printed `1.7.12` (`exit_code=0`, `hle_calls=492`, `wall=232.28ms`).
- `gh_proj/.github/workflows/ok.yml`: exited `0`.
- `gh_proj/.github/workflows/bad.yml`: caught `label "bogus-os-999" is unknown` with valid label suggestions (`exit_code=1`, expected).

### 10. `vale-cli/vale` `v3.33.1` (MIT, Go)
- Imports: `50/50` (`unresolved=0`).
- `--version`: printed `vale version 3.33.1` (`exit_code=0`, `hle_calls=1275`, `wall=513.66ms`).
- `--config=vale_proj/.vale.ini --output=JSON vale_proj/doc.md`: emitted exact JSON alert (`"Check": "Demo.Word"`, `"Message": "Avoid 'synergy'."`, `"Match": "synergy"`, `"Span": [19, 25]`, `"Line": 2`, `exit_code=0`, `hle_calls=1422`, `wall=373.74ms`).

### 11. `anchore/syft` `v1.58.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `399,872` relocs).
- `--version`: printed `syft 1.58.0` (`exit_code=0`, `hle_calls=2625`, `wall=1044.43ms`).
- `scan dir:sbom_src -o cyclonedx-json=sbom.cdx.json`: emitted valid CycloneDX 1.7 SBOM `sbom.cdx.json` (`404` B, `exit_code=0`, `hle_calls=9132`, `wall=5476.69ms`).

### 12. `google/yamlfmt` `v0.21.0` (Apache-2.0, Go)
- Imports: `46/46` (`unresolved=0`).
- `-version`: printed `yamlfmt 0.21.0 (21ca532)` (`exit_code=0`, `hle_calls=308`, `wall=198.17ms`).
- `-` (stdin): formatted `name:   anotherlayer\nitems: [1,   2,3]\n` to `name: anotherlayer\nitems: [1, 2, 3]\n` (`exit_code=0`, `hle_calls=468`, `wall=1550.77ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`meta/hermes` `icudt64.dll` PE32 data-only resource DLL:** The official Windows x64 Hermes bundle ships `icudt64.dll` with a 32-bit `machine=0x014c` header containing only the `icudt64_dat` data export. `al-loader` currently rejects `icudt64.dll` before `hermes.exe` and `hvm.exe` can load `icuuc64.dll` / `icuin64.dll`. Supporting data-only PE32 resource DLLs in `crates/al-loader/` will unlock full `hermes.exe` and `hvm.exe`.
2. **`llama-bench.exe` dynamic CPU backend (`ggml-cpu-alderlake.dll`):** Loaded `T:\ggml-rpc.dll` and `T:\ggml-cpu-alderlake.dll` and exited with `rc=-5`. Worth investigating CPU feature selection / instruction handling in `crates/al-runtime/`.
3. **`llama-fit-params.exe --help`:** Timed out after `45s` while probing backends under `--no-gpu`.
4. **`yamlfmt.exe messy.yaml` disk reads:** Confirmed the known Entry #797 `hle_get_console_mode` issue in `crates/al-runtime/src/linux64_exec.rs` (`read messy.yaml: The handle is invalid.`), while stdin mode works cleanly.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly under `/tmp/al-batch23/` in WSL (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `yara.zip` | 2,238,893 | `5e7124f173ed442458429ac0f79a4db2c024cc183c595737d477a7575d81e6dc` | `https://github.com/VirusTotal/yara/releases/download/v4.6.0/yara-4.6.0-2443-win64.zip` (BSD-3-Clause) |
| `llama.zip` | 27,768,959 | `786bab26212902096b83a302f2cc6b80e45ebde00129965084f0624902338d33` | `https://github.com/ggml-org/llama.cpp/releases/download/b13681/llama-b13681-bin-win-cpu-x64.zip` (MIT) |
| `wavpack.zip` | 426,226 | `ad5e94bcde6f4edfc859210d98f144f225805a391c633c68f6dbb15a9e52570e` | `https://github.com/dbry/WavPack/releases/download/5.9.0/wavpack-5.9.0-x64.zip` (BSD-3-Clause) |
| `wasm3.exe` | 423,424 | `9373246d055e256e3113764ac88b78d2cbd6e8e3c05e4e437d01ec72918c8d25` | `https://github.com/wasm3/wasm3/releases/download/v0.9.1-beta.1/wasm3-win-x64.exe` (MIT) |
| `hermes.tar.gz` | 18,072,056 | `485907ae87f267f7901f45c12979fea9703967ee2fa930bab887d022de9d6478` | `https://github.com/meta/hermes/releases/download/v0.13.0/hermes-cli-windows.tar.gz` (MIT) |
| `odin.zip` | 163,051,966 | `d2eb99e47200927217e45a7be8de807178bf635111ff43041795290fa2ddaea8` | `https://github.com/odin-lang/Odin/releases/download/dev-2026-12/odin-windows-amd64-dev-2026-12.zip` (Zlib) |
| `prom.tar.gz` | 117,513,905 | `08fe5229eb2feb58c0ae898c96b6fa74288924ae3f92db139fecbe3bd47c7e19` | `https://github.com/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.windows-amd64.tar.gz` (Apache-2.0) |
| `buf.exe` | 51,742,208 | `afa9d3ec29d0cfe48b6e93470b77391fe2416c24ed6428a39840fe55f1361a74` | `https://github.com/bufbuild/buf/releases/download/v1.76.0/buf-Windows-x86_64.exe` (Apache-2.0) |
| `actionlint.zip` | 2,479,065 | `6e7241b51e6817ea6a047693d8e6fed13b31819c9a0dd6c5a726e1592d22f6e9` | `https://github.com/rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_windows_amd64.zip` (MIT) |
| `vale.zip` | 14,202,993 | `ba70a64e565e384a9dd7a6c9089a0fb1dd0081c5bf312b1dcf9dfaacd63b5c50` | `https://github.com/vale-cli/vale/releases/download/v3.33.1/vale_3.33.1_Windows_64-bit.zip` (MIT) |
| `syft.zip` | 30,624,992 | `ded1dc54ffa38b527ec49d075ae3725ed1b772582c0388a848cfdaebbae73d5f` | `https://github.com/anchore/syft/releases/download/v1.58.0/syft_1.58.0_windows_amd64.zip` (Apache-2.0) |
| `yamlfmt.tar.gz` | 2,015,541 | `07f80ce5d741eb4b0a9380ac78a19c7cb5bd44e2a9a47a5a04839e3ba54dd463` | `https://github.com/google/yamlfmt/releases/download/v0.21.0/yamlfmt_0.21.0_Windows_x86_64.tar.gz` (Apache-2.0) |

### Key Extracted Binaries and Verified Outputs

- `yara64.exe` (`2,426,368` B): `6b4897b945f408080645ec06e2d2540f067a57a68d5e5830781cdc1d88fc41e2`
- `yarac64.exe` (`2,371,584` B): `1e9ff85a0d866501b86879f32032573afe8f49c2b6714df8678a89e9b4458178`
- `llama-cli.exe` (`9,728` B): `2465335d240824afaf33d3026864c1afb30de1278a2e7f60ff7f80b453feff71`
- `llama-gguf-split.exe` (`61,952` B): `51a4ebbc3f3e2d43089259f6f0c54a0c6b8c254a623d8edcb90e78e8a4bd9191`
- `llama-connect.exe` (`11,804,160` B): `b3d08d4e2fdc4e27722903bf7716c47b2caad6fa9790d211f172acaf0055a82b`
- `ggml-base.dll` (`892,416` B): `51d8d6a45451f743f7e19a854f3219596dee891bb138a6e342c8624df5494812`
- `llama.dll` (`4,719,104` B): `a2b895749a35414349b5fcff8e8dd8ddcd0b190f0b606b08a2f5866307383d84`
- `wavpack.exe` (`321,536` B): `e26ad2ed3c8e417bd62e0b8eb4ee9b9e2f261a859c9cc18c99026e2b7f8fc661`
- `wvunpack.exe` (`185,856` B): `9ed083b1c80392e1035125d1576c39151079ff160fb6bf7635e782186c11aae7`
- `hermesc.exe` (`1,999,872` B): `c2628aa701a1ed50e1a53759f4a310502825318a0bad35b1d4780309f441eea8`
- `hbcdump.exe` (`738,816` B): `414ccf4854d7fe39916d44c9a18b6f7a5f4a39a9fe30e5b1cd76f47e38f6561f`
- `odin.exe` (`4,482,048` B): `eeb5d026e126f8e210d0f67b8b318e6c9318b07b905392dddd84fcab5c64a0a0`
- `LLVM-C.dll` (`71,938,048` B): `33d7f6e569dbcf119d3789a5662b6ba43a6f88f4f0c6df3a95ea27c668118356`
- `promtool.exe` (`127,603,712` B): `b3e4915b511c1d57eeb7faad953e4959c1ae7a67bcc1e75c252f831bfc3007ff`
- `prometheus.exe` (`153,790,976` B): `c5143c25cbbaca1014c5aa677d097526a851065f992b423032e7793820752f4f`
- `actionlint.exe` (`6,432,768` B): `54ca21be3de4c7cfa26914aa8b61bd76bf573ef3caac5f80d110558cdf241718`
- `vale.exe` (`33,484,288` B): `21fc54525171f6140601d8fa63a23bcc0d8deeab87e2fff173c20fd242f77c73`
- `syft.exe` (`90,168,320` B): `7d55c7fc2457822143dacde5233dba101e33a730839a4ec70bc73a3e78bbd1d7`
- `yamlfmt.exe` (`4,911,104` B): `24e901b6b37084da07f5ca09458d1b9d40e40cd950985dcb42aeeb72f9e9e549`
- `work/sample.yarc` (`5,468` B): `ede3eed0de4e4c480669c42021e4a09f644aebb311040fb98a6a38e3af7ec6e4`
- `work/tone.wv` (`2,672` B): `fe9d7b0cc77bf5f72728c5e04e4244e6aab6f5f45ecf7cd658e84aca7a0a9591`
- `work/tone_dec.wav` (`8,864` B): `aab1bbfd518cd16c591c3985c82a5acf7de183426680ec2c150f71b534cef680`
- `work/hello.hbc` (`533` B): `600cf371425d2293233ced6216e2e3201a885f37aeb77b2392813a7f879a70b1`
- `work/buf_desc.bin` (`383` B): `9439ade38d1ddadaee1fae289133dfd5db0e4ea41538c9fc49f3691cacaf17f7`
- `work/sbom.cdx.json` (`404` B): `eefcaf796052d323f43994fb5a9d6276d016d23a95b71f9912dc336ff7f281be`
- `work/tiny.gguf` (`256` B): `f5206d36a80a469c2d6d80a7688591f1a34c347d0b9454b3e275bb55708656c7`
- `work/merged.gguf` (`704` B): `726738e43fee001edb2791c1b3c6591a2f49e409e43b90fbe39b1d47186b6a3c`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 2 -- -D warnings`: passed (`0` code warnings).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch23 -- --test-threads=1`: passed (`8 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch23 -- --test-threads=1`: passed (`8 passed; 0 failed; 0 ignored; 0.14s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.03s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-811`: passed (`1712` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-811`: passed (`48` progress/trace files validated).
