# Entry #827: M12 Batch 26 Real Win64 C, C++, Lua, LLVM, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry827-m12-batch26-real-cpp-go-win32-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified **14 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / Zlib)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/tmp/al_batch26/` in WSL and `/mnt/d/AnotherLayer-cache/tmp-batch26/` and never committed) spanning real human-written C, C++ MSVC, C/Lua MSVC, Go + LLVM 22, and Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`k2-fsa/sherpa-onnx` `2.0.4` (`nightly`) + Microsoft `onnxruntime.dll` `1.32.0`** (Apache-2.0, C++ MSVC): `sherpa-onnx-version.exe`, `sherpa-onnx-offline.exe`, `sherpa-onnx-offline-tts.exe`, `sherpa-onnx-vad.exe`, `sherpa-onnx-keyword-spotter.exe`
2. **`xmake-io/xmake` `v3.1.3`** (Apache-2.0, C/Lua MSVC): `xmake.exe`
3. **`tinygo-org/tinygo` `v0.45.0`** (BSD-3-Clause, Go + C++/LLVM 22.1.4): `tinygo.exe`
4. **`zlib-ng/zlib-ng` `2.3.3`** (Zlib, C MSVC): `minigzip.exe`, `minideflate.exe`, `zlib-ng2.dll`
5. **`google/osv-scanner` `v2.8.1`** (Apache-2.0, Go): `osv-scanner.exe`
6. **`derailed/k9s` `v0.60.0`** (Apache-2.0, Go): `k9s.exe`
7. **`open-policy-agent/conftest` `v0.71.1`** (Apache-2.0, Go): `conftest.exe`
8. **`smallstep/cli` `v0.31.1`** (Apache-2.0, Go): `step.exe`
9. **`go-delve/delve` `v1.28.0`** (MIT, Go): `dlv.exe`
10. **`pdfcpu/pdfcpu` `v0.16.4`** (Apache-2.0, Go): `pdfcpu.exe`
11. **`wader/fq` `v0.18.0`** (MIT, Go): `fq.exe`
12. **`antonmedv/fx` `40.0.2`** (MIT, Go): `fx.exe`
13. **`ffuf/ffuf` `v2.3.0`** (MIT, Go): `ffuf.exe`
14. **`muesli/duf` `v0.9.1`** (MIT, Go): `duf.exe`

Also tested and documented as follow-ups (not counted in the 14 passes):
- **`dundee/gdu` `v6.0.0`** (MIT, Go): `gdu_windows_amd64.exe --version` exited `1` with `Error: opening log file: open nul: The parameter is incorrect.`
- **`TomWright/dasel` `v3.12.1`** (MIT, Go): `--version` rendered full CLI usage (`exit_code=80`), while the `version` subcommand exited `1` without stdout.

All prior M12 devlogs (`03*` through `08*`) were checked first so no previously verified apps were repeated (`putty`/`puttygen`, `flatc`, `protoc`, `spirv-cross`, `jq`, `esbuild`, `crane`, `syft`, `ktx`, `lazygit`, `gh`, `tracy`, `sokol`, `dav1d`, `capnp`, `restic`, `shfmt`, `gojq`, `helm`, `mlr`, `nvtt`, `openjpeg`, `libdeflate`, `etcd`, `trivy`, `grype`, `glow`, `gum`, `croc`, `pocketbase`, `lazydocker`, `z3`, `whisper.cpp`, `vcpkg`, `c3c`, `v`, `yara`, `llama.cpp`, `wavpack`, `wasm3`, `hermes`, `odin`, `prometheus`, `buf`, `actionlint`, `vale`, `yamlfmt` were all skipped).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch26.rs`)

Implemented **1 missing Win64 COM export** (zero duplicates with earlier batches), unlocking the entire **`k2-fsa/sherpa-onnx` + Microsoft `onnxruntime.dll`** C++ MSVC suite:

- **`ole32.dll` / `combase.dll` (1 export):**
  - `CoDisconnectObject`: validates `pUnk` (returns `E_INVALIDARG` if null or below `0x10000`) and disconnects external/marshaled references. Because this single-process sandbox attaches no out-of-process DCOM stub manager or proxy references to `pUnk`, disconnecting a valid in-process object returns `S_OK` without altering the caller's reference count, matching the Windows SDK contract for in-process objects.

Wired `human_cpp_batch26::classify_export` in the wildcard arm of `classify_win64_os_symbol` and `human_cpp_batch26::lookup_export` in the `"ole32.dll" | "combase.dll"` arm of `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/mnt/d/AnotherLayer-cache/tmp-batch26/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `k2-fsa/sherpa-onnx` `2.0.4` (`nightly`) + Microsoft `onnxruntime.dll` `1.32.0` (Apache-2.0, C++ MSVC)
- Unlocked by `ole32.dll!CoDisconnectObject`: previously all `sherpa-onnx` executables failed while loading `onnxruntime.dll` (`missing ole32.dll!CoDisconnectObject`).
- `onnxruntime.dll` (`24,406,528` B): `42,241` functions, `4,396,972` decoded insns, `44,758` relocs, `1` rewritten `clzero` site, `268/268` covered (`unsupported=0`).
- `sherpa-onnx-version.exe`: printed `sherpa-onnx version : 2.0.4`, `sherpa-onnx Git SHA1: a6201488`, `onnxruntime version : 1.32.0` (`exit_code=0`, `hle_calls=2479`, `dyn_load=18`, `dyn_proc=33`, `wall=883.44ms`).
- `sherpa-onnx-offline.exe --help`: printed full non-streaming ASR usage (`exit_code=0`, `hle_calls=6321`, `tls_callbacks=2`, `seh_entries=8947`, `wall=842.92ms`).
- `sherpa-onnx-offline-tts.exe --help`: printed full offline TTS usage (`exit_code=0`, `hle_calls=4877`, `seh_entries=7739`, `wall=698.00ms`).
- `sherpa-onnx-vad.exe --help`: printed full VAD usage (`exit_code=0`, `hle_calls=3367`, `seh_entries=2985`, `wall=643.93ms`).
- `sherpa-onnx-keyword-spotter.exe --help`: exited `0` (`hle_calls=3700`, `seh_entries=3551`).

### 2. `xmake-io/xmake` `v3.1.3` (Apache-2.0, C/Lua MSVC)
- Imports: `205/205` across 7 DLLs (`hle=21`, `host=181`, `unresolved=0`, `2,976` SEH entries, `2,250` relocs).
- `xmake.exe --version`: printed `xmake v3.1.3+HEAD.e844abc40, A cross-platform build utility based on Lua` (`exit_code=0`, `hle_calls=183137`, `hle_errors=0`, `wall=1470.92ms`).
- `xmake.exe lua hello.lua`: executed Lua script from disk and printed `AnotherLayer xmake lua ok: 42` (`exit_code=0`, `hle_calls=184951`, `hle_errors=0`, `wall=1281.84ms`).

### 3. `tinygo-org/tinygo` `v0.45.0` (BSD-3-Clause, Go + C++/LLVM 22.1.4)
- Imports: `334/334` across 18 DLLs (`hle=28`, `host=304`, `unresolved=0`, `4` TLS callbacks, `184,683` SEH entries, `317,176` relocs, `24,445,307` decoded insns).
- `tinygo.exe version`: printed `tinygo version 0.45.0 windows/amd64 (using go version <unknown> and LLVM version 22.1.4)` (`exit_code=0`, `hle_calls=2194`, `hle_errors=0`, `wall=2516.48ms`).
- `tinygo.exe env TINYGO_ARCH`: exited `0` (`hle_calls=2098`, `hle_errors=0`, `wall=2637.13ms`).

### 4. `zlib-ng/zlib-ng` `2.3.3` (Zlib, C MSVC)
- Imports: `minigzip.exe` `72/72` (`unresolved=0`); `zlib-ng2.dll` `45/45` (`unresolved=0`).
- `minigzip.exe -k -9 payload.txt`: compressed `9,400` B `payload.txt` to `114` B `payload.txt.gz` (magic `1f8b0800`, `exit_code=0`, `hle_calls=18`, `wall=139.09ms`). Python `gzip.decompress` matched `payload.txt` byte-for-byte (`exact_match=True`).
- `minigzip.exe -d -k py_payload.txt.gz`: decompressed Python-generated `py_payload.txt.gz` back to `9,400` B `py_payload.txt`, matching `payload.txt` byte-for-byte (`exit_code=0`, `exact_match=True`).
- `minigzip.exe -c payload.txt`: streamed `896` B valid gzip output (`1f8b0800`, `exit_code=0`).

### 5. `google/osv-scanner` `v2.8.1` (Apache-2.0, Go)
- Imports: `48/48` (`unresolved=0`, `289,492` relocs, `52,216` SEH entries).
- `--version`: printed `osv-scanner version: 2.8.1`, `osv-scalibr version: 0.5.4` (`exit_code=0`, `hle_calls=2175`, `wall=904.77ms`).

### 6. `derailed/k9s` `v0.60.0` (Apache-2.0, Go)
- Imports: `48/48` (`unresolved=0`, `562,838` relocs, `130,367` SEH entries).
- `version`: printed `Version: v0.60.0`, `Commit: 04f008ac9822ce10cac1483a45e372ae75a6208d` (`exit_code=0`, `hle_calls=2821`, `wall=1631.38ms`).

### 7. `open-policy-agent/conftest` `v0.71.1` (Apache-2.0, Go)
- Imports: `48/48` (`unresolved=0`, `398,476` relocs, `59,882` SEH entries).
- `--version`: printed `Conftest: 0.71.1`, `OPA: 1.21.1` (`exit_code=0`, `hle_calls=1269`, `wall=985.73ms`).
- `test -p policy deploy.yaml`: evaluated Rego policy from disk against Kubernetes Deployment YAML and printed `1 test, 1 passed, 0 warnings, 0 failures, 0 exceptions` (`exit_code=0`, `hle_calls=2087`, `wall=1442.52ms`).

### 8. `smallstep/cli` `v0.31.1` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `201,256` relocs, `37,941` SEH entries).
- `version`: printed `Smallstep CLI/0.31.1 (windows/amd64)` (`exit_code=0`, `hle_calls=1331`, `wall=573.37ms`).

### 9. `go-delve/delve` `v1.28.0` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `88,410` relocs, `12,322` SEH entries).
- `version`: printed `Delve Debugger`, `Version: 1.28.0`, `Build: 3dec3831421c56c7637ed2b7172de231a3e0215f` (`exit_code=0`, `hle_calls=1182`, `wall=403.31ms`).

### 10. `pdfcpu/pdfcpu` `v0.16.4` (Apache-2.0, Go)
- Imports: `48/48` (`unresolved=0`, `54,600` relocs, `13,128` SEH entries).
- `version`: printed `version: 0.16.4`, `go: go1.27.3` (`exit_code=0`, `hle_calls=495`, `wall=370.02ms`).
- `info minimal.pdf`: parsed `minimal.pdf` from disk and printed `PDF version: 1.4`, `Page count: 1`, `Page sizes: 200.00 x 200.00 points` (`exit_code=0`, `hle_calls=658`, `wall=371.24ms`).

### 11. `wader/fq` `v0.18.0` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `64,766` relocs, `9,715` SEH entries).
- `--version`: printed `0.18.0 (windows amd64 go1.27.0)` (`exit_code=0`, `hle_calls=1874`, `wall=325.00ms`).
- `-n "19 + 23"`: evaluated expression and printed `42` (`exit_code=0`, `hle_calls=2138`, `wall=206.05ms`).

### 12. `antonmedv/fx` `40.0.2` (MIT, Go)
- Imports: `50/50` (`unresolved=0`, `60,118` relocs, `13,788` SEH entries).
- `--version`: printed `40.0.2` (`exit_code=0`, `hle_calls=484`, `wall=204.51ms`).

### 13. `ffuf/ffuf` `v2.3.0` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `46,048` relocs, `9,568` SEH entries).
- `-V`: printed `ffuf version: 2.3.0` (`exit_code=0`, `hle_calls=451`, `wall=261.32ms`).

### 14. `muesli/duf` `v0.9.1` (MIT, Go)
- Imports: `46/46` (`unresolved=0`, `16,776` relocs, `2,588` SEH entries).
- `--version`: printed `duf 0.9.1 (b2f01a1ecbfd1af63015b83296c50a95260f97b1) (built on 2025-09-08)` (`exit_code=0`, `hle_calls=350`, `wall=172.70ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`dundee/gdu` `v6.0.0` `open nul`:** Exited `1` with `Error: opening log file: open nul: The parameter is incorrect.` during startup log initialization.
2. **`TomWright/dasel` `v3.12.1` `version` subcommand:** `--version` displays full CLI help (`exit_code=80`), while `version` exits `1` without stdout.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly outside the repo (`/tmp/al_batch26/` and `/mnt/d/AnotherLayer-cache/tmp-batch26/`, never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `sherpa.tar.bz2` | 49,014,743 | `f22df3b97cbee63ae8bda3eb178f6f9e3b37be19b158c74b026997411cffb3d5` | `https://github.com/k2-fsa/sherpa-onnx/releases/download/nightly/sherpa-onnx-nightly-windows-x64-shared.tar.bz2` (Apache-2.0) |
| `xmake.exe` | 3,257,856 | `f8171a7132e9a7f6bf00e587fc6709266b179d3ada80a5c23a6731eee1af6974` | `https://github.com/xmake-io/xmake/releases/download/v3.1.3/xmake-bundle-v3.1.3.win64.exe` (Apache-2.0) |
| `tinygo.zip` | 180,935,020 | `62c5b0d032720efe67832ae1a54224971d9acd82ac5a3e2f314dcf72d3206e0e` | `https://github.com/tinygo-org/tinygo/releases/download/v0.45.0/tinygo0.45.0.windows-amd64.zip` (BSD-3-Clause) |
| `zlib-ng.zip` | 328,557 | `c317cdc55c3c1fb03d27190b1d9ff09c58b3c8534df87f3e9a55e88e433c3b5e` | `https://github.com/zlib-ng/zlib-ng/releases/download/2.3.3/zlib-ng-win-x86-64.zip` (Zlib) |
| `osv-scanner.exe` | 64,193,024 | `aa70d283726977941ff7a0f227601f763b359b68d81f24e8514e7fe7b90809af` | `https://github.com/google/osv-scanner/releases/download/v2.8.1/osv-scanner_windows_amd64.exe` (Apache-2.0) |
| `k9s.zip` | 45,171,931 | `054cf1ccfb98971d7518ebe35006b1f61cf3e08cab16a7f82ee69d2cff01e226` | `https://github.com/derailed/k9s/releases/download/v0.60.0/k9s_Windows_amd64.zip` (Apache-2.0) |
| `conftest.zip` | 23,452,528 | `34d623334b5e7ed4465bf62a4cb3b092684859cd3d224bbd390925a0852b922a` | `https://github.com/open-policy-agent/conftest/releases/download/v0.71.1/conftest_0.71.1_Windows_x86_64.zip` (Apache-2.0) |
| `step.zip` | 15,458,893 | `14fb724b041adea20ceac5d356366a0b93d56eb8d156d7e800f6609601ad901d` | `https://github.com/smallstep/cli/releases/download/v0.31.1/step_windows_0.31.1_amd64.zip` (Apache-2.0) |
| `dlv.zip` | 12,489,377 | `d08e8555482175234a65e0f43a680045827037082cf3e5619e6e665d2120ed14` | `https://github.com/go-delve/delve/releases/download/v1.28.0/dlv_1.28.0_windows_amd64.zip` (MIT) |
| `pdfcpu.zip` | 7,086,950 | `faf6c51d6f54d96a8c1ad5beee02143460b8ae97bd9630cbab1a253adaa43558` | `https://github.com/pdfcpu/pdfcpu/releases/download/v0.16.4/pdfcpu_0.16.4_Windows_x86_64.zip` (Apache-2.0) |
| `fq.zip` | 4,924,380 | `b255a2f2716a25132607f235e6cb564659ad037eb8bf48d60815edd82f21758d` | `https://github.com/wader/fq/releases/download/v0.18.0/fq_0.18.0_windows_amd64.zip` (MIT) |
| `fx.exe` | 22,725,632 | `9bd2715d51cbbb478720f060a04fc0501ca5a66e24782652ff423aa86735fe06` | `https://github.com/antonmedv/fx/releases/download/40.0.2/fx_windows_amd64.exe` (MIT) |
| `ffuf.zip` | 4,497,208 | `091c8a22d0c7fbe07d343b3ae2c213dbd37b38a8a2ed40631fcd3128ea1764fb` | `https://github.com/ffuf/ffuf/releases/download/v2.3.0/ffuf_2.3.0_windows_amd64.zip` (MIT) |
| `duf.zip` | 1,362,804 | `503934be81f847d9ddb1b739834217480633435ad16515dd199e372c0b2e1afc` | `https://github.com/muesli/duf/releases/download/v0.9.1/duf_0.9.1_windows_x86_64.zip` (MIT) |
| `gdu.zip` (follow-up: `open nul`) | 8,135,421 | `832cf6301fd61fdfabdb363c44bc6c4abd18f44d1a333c9e7620bfe459a79eb5` | `https://github.com/dundee/gdu/releases/download/v6.0.0/gdu_windows_amd64.exe.zip` (MIT) |
| `dasel.exe` (follow-up: `version` rc=1) | 13,168,128 | `29d73c87bec630fe3188309f043e022d3a1dcb5e282609a1f5727b57f36f2c5a` | `https://github.com/TomWright/dasel/releases/download/v3.12.1/dasel_windows_amd64.exe` (MIT) |

### Key Extracted Binaries and Verified Outputs

- `sherpa-onnx-version.exe` (`743,424` B): `411ada75e4753f6429ff4fd2b92d97ddc0a9916b7394ca7dde2fcb93a012481a`
- `sherpa-onnx-offline.exe` (`3,949,568` B): `8b22b2cf5913e9e29cd87c262e1828f695691fb3d8f573fb17e805381a7da924`
- `sherpa-onnx-offline-tts.exe` (`3,118,592` B): `cd4d9db65e81c4472c7de10925ac9d58adb784c894737bb2c1b909a147fc3076`
- `sherpa-onnx-vad.exe` (`1,421,312` B): `26c6efe348f4740069b3868f91ac636ba152445740c6b065be4ef6022d0c464a`
- `onnxruntime.dll` (`24,406,528` B): `666b00c59f04d0e21a9f6258f12216a4bda07165c5105db377761900d6b39454`
- `xmake.exe` (`3,257,856` B): `f8171a7132e9a7f6bf00e587fc6709266b179d3ada80a5c23a6731eee1af6974`
- `tinygo.exe` (`270,001,291` B): `1f7bc20ca5b8dc6305ecf83fbf1bab2b4d67af9d38a6d0cb8e5e0f90972cd9e7`
- `minigzip.exe` (`137,216` B): `0bad133b142ec9a096a1617cfdc6d1f6daaf393bb3839058836f4f93aec772f0`
- `zlib-ng2.dll` (`153,600` B): `dd614192a5d4faf278d36ea2e70040c669dc059aaee570b5d8b2338ae1ec726e`
- `osv-scanner.exe` (`64,193,024` B): `aa70d283726977941ff7a0f227601f763b359b68d81f24e8514e7fe7b90809af`
- `k9s.exe` (`142,039,552` B): `94d5be78304792dea8fab73aecb17fd98d83b937f43bb6d0cc474cb294f0c65d`
- `conftest.exe` (`75,658,752` B): `bc81aaf9c5d0b40b824ba1ec83f3b216c4c717c28109061bcd1c57fc395c0a1f`
- `step.exe` (`45,338,624` B): `5399cf64b45b649dde568737c5583de053f9e6d4ed715a792609f262edba2cad`
- `dlv.exe` (`23,169,536` B): `316223648aff910a73f82944e1a10e50f9ca4b0384e29293a8d728c047b3400f`
- `pdfcpu.exe` (`17,760,256` B): `403350be7ddac66fa3d44ac62e936e06cfcbf77bef85fb5a9570eae3ed6486f4`
- `fq.exe` (`13,281,792` B): `a1c9b2076844cecb86233c5a202179676d636753377bf6a9ff17dac6b7b140cf`
- `fx.exe` (`22,725,632` B): `9bd2715d51cbbb478720f060a04fc0501ca5a66e24782652ff423aa86735fe06`
- `ffuf.exe` (`10,944,000` B): `fc037eb381e871ef416f9097380eee5daf8d8c99c7af6a7ef3880748f89ed1ea`
- `duf.exe` (`3,410,432` B): `d30824f5487f7bdaea54df214aa5eb26ec3b85f41c02f706598773e79ce03611`
- `work/payload.txt` (`9,400` B): `e434aeea48ec1a8756da0f21e465aeb6da55d6080503e70fb37f7d402928e91e`
- `work/payload.txt.gz` (`114` B): `b88d263af92aecc60e9d264c3121605ddac85766e5502f81589e606caf5d73b6`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib -j 4 -- -D warnings`: passed (`0` code warnings).
  - `cargo test -p al-hle -j 4 --lib human_cpp_batch26`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --lib -j 2 -- -D warnings`: passed (`0` warnings).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch26`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.04s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-827`: passed (`1802` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-827`: passed (`48` progress/trace files validated).
