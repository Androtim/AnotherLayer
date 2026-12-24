# Entry #816: M12 Batch 24 Real Win64 C, C++, V, C3/LLVM, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry816-m12-batch24-real-cpp-go-zig-win32-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified **11 strictly permissive (MIT / Apache-2.0)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `D:\AnotherLayer-cache\tmp-batch24\` / `/mnt/d/AnotherLayer-cache/tmp-batch24/` and never committed) spanning battle-tested human-written C, C++, V, C3/LLVM 23, and Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`Z3Prover/z3` `z3-5.5.0`** (MIT, C++ MSVC): `z3.exe`
2. **`ggml-org/whisper.cpp` `v1.8.2`** (MIT, C/C++ MSVC): `whisper-cli.exe`, `whisper-bench.exe` (+ `whisper.dll`, `ggml.dll`, `ggml-cpu.dll`, `ggml-base.dll`)
3. **`microsoft/vcpkg-tool` `2026-11-30`** (MIT, C++ MSVC): `vcpkg.exe`
4. **`c3lang/c3c` `v0.8.7`** (MIT, C/C++ + LLVM 23.1.6): `c3c.exe`, `c3fmt.exe`
5. **`vlang/v` `weekly.2026.50`** (MIT, V/C): `v.exe`
6. **`google/go-containerregistry` `v0.22.1`** (Apache-2.0, Go): `crane.exe`
7. **`tsenart/vegeta` `v12.13.0`** (MIT, Go): `vegeta.exe`
8. **`oras-project/oras` `v1.5.0`** (Apache-2.0, Go): `oras.exe`
9. **`bazelbuild/buildtools` `v10.3.0`** (Apache-2.0, Go): `buildifier.exe`, `buildozer.exe`
10. **`fullstorydev/grpcurl` `v1.9.4`** (MIT, Go): `grpcurl.exe`
11. **`regclient/regclient` `v0.12.0`** (Apache-2.0, Go): `regctl.exe`

Also tested and documented as follow-ups (not counted in the 11 strictly permissive passes):
- **`leejet/stable-diffusion.cpp` `master-1300-43c763e`** (MIT, C/C++ MSVC): `human_cpp_batch24` unlocked its missing `VCOMP140.DLL!_vcomp_reduction_i4` import in `ggml-base.dll`, eliminating the unresolved import failure; `--help` / `--version` subsequently timed out during backend discovery under `--no-gpu` (matching Entry #811's `llama-fit-params.exe` observation).
- **`cvc5/cvc5` `cvc5-1.5.0`** (BSD-3-Clause source, **excluded** from the permissive count): `cvc5.exe --version` exited `0` (`5,163` HLE calls, `0` errors, `wall=677.41ms`), and its own version banner reported static linkage against LGPLv3 GMP, MPFR, and LibPoly.

All prior batches (`07*` and `08*`) were checked first; `puttygen`/`plink`, `flatc`, `protoc`, `spirv-cross`, `jq`, `esbuild`, `yq`, `syft`, and `ktx` were skipped as already covered in earlier entries.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch24.rs`)

Implemented **8 missing Win64 exports** (zero duplicates with earlier batches), wired into `msvcp140.dll`, `vcomp140.dll` / `urlmon.dll`, and the wildcard `classify_export` fallback arm in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`vcomp140.dll` (4 exports, unlocking `whisper-cli.exe`, `whisper-bench.exe`, and `ggml-base.dll` in `sd-cli.exe`):**
  - `_vcomp_single_begin` (returns `1` in the single-threaded OpenMP team model matching `human_cpp_batch6`)
  - `_vcomp_single_end` (paired exit for `#pragma omp single`)
  - `_vcomp_reduction_i4` (atomic CAS 32-bit signed integer reduction matching `human_cpp_batch6::hle_vcomp_reduction_r8` opcode encoding for add, sub, mul, bit-and, bit-or, bit-xor, logical-and, and logical-or, plus ASCII operator tags)
  - `omp_get_num_threads` (returns `1` matching `human_cpp_batch6::omp_get_max_threads` / `omp_get_thread_num`)
- **`msvcp140.dll` (4 exports, unlocking `Z3Prover/z3` `z3.exe`):**
  - `??0?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z` (delegates to `msvcp140_ext::hle_ios_ctor`, stores `sb` at `+0x48`, and sets `_Mystate` at `+0x10` to `ios_base::badbit` if `sb` is null)
  - `?_Getfalse@_Locinfo@std@@QEBAPEBDXZ` (returns static NUL-terminated `"false"`)
  - `?_Gettrue@_Locinfo@std@@QEBAPEBDXZ` (returns static NUL-terminated `"true"`)
  - `?copyfmt@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAAEAV12@AEBV12@@Z` (copies `_Except`, `_Fmtfl`, `_Prec`, `_Wide`, `_Ploc`, `_Tiestr`, and `_Fillch` from `rhs` into `this` when `this != rhs`, preserving `_Mystate` and `_Mystrbuf`)

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/mnt/d/AnotherLayer-cache/tmp-batch24/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `Z3Prover/z3` `z3-5.5.0` (MIT, C++ MSVC)
- Imports: `288` (`hle=9`, `host=277`, `unresolved=0` after batch 24 exports; `24,532` relocs, `45,308` SEH entries, `0` AMD-only rewrite sites).
- `--version`: printed `Z3 version 5.5.0 - 64 bit - build hashcode a73b5d76aeb833b3e5a7cc4be0d5d4a300994b6c` (`exit_code=0`, `hle_calls=597`, `wall=6662.41ms`).
- `sample_sat.smt2` (`QF_LIA`: `x + y = 42`, `x - y = 4`): solved live and printed `sat` with `((x 23) (y 19))` (`exit_code=0`, `hle_calls=35267`, `wall=959.28ms`).
- Follow-up: `sample_unsat.smt2` exited via `CxxThrowException(.?AVtactic_exception@@)` (`0xe06d7363`, `hle_calls=24774`, `wall=1121.43ms`).

### 2. `ggml-org/whisper.cpp` `v1.8.2` (MIT, C/C++ MSVC)
- Dynamically loaded 5 companion DLLs (`whisper.dll`, `ggml.dll`, `ggml-cpu.dll`, `ggml-base.dll`, and OpenMP HLE `vcomp140.dll`) with `hle_errors=0` and `0` AMD-only rewrite sites. (Static `--inspect` counts the companion DLL imports as `38`/`13` prior to side-by-side loading.)
- `whisper-cli.exe --help`: printed full CLI and Voice Activity Detection options (`exit_code=0`, `hle_calls=3489`, `wall=2055.37ms`, `132,272` CRT math calls).
- `whisper-bench.exe --help`: printed full benchmark usage (`exit_code=0`, `hle_calls=2954`, `wall=689.99ms`).
- `whisper-bench.exe -w 1 -t 1`: executed live memory bandwidth benchmark: `memcpy: 22.65 GB/s (heat-up)`, `21.25 GB/s (1 thread)`, `22.18 GB/s (1 thread)`, `sum: -1535999604.000000` (`exit_code=0`, `hle_calls=3053`, `wall=8025.40ms`).

### 3. `microsoft/vcpkg-tool` `2026-11-30` (MIT, C++ MSVC)
- Imports: `246` (`hle=35`, `host=209`, `unresolved=0`, `11,666` relocs, `10,857` SEH entries, `0` AMD-only rewrite sites).
- `--version`: printed `vcpkg package management program version 2026-11-30-43a535d19973ad34883828ded8ccac274e6905ed` (`exit_code=0`, `hle_calls=1018`, `wall=2921.10ms`).
- `help`: exited `1` reporting expected missing `.vcpkg-root` (`find_file_recursively_up("T:\vcpkg.exe", ".vcpkg-root"): Win32 error 0x0000010B.`).

### 4. `c3lang/c3c` `v0.8.7` (MIT, C/C++ + LLVM 23.1.6)
- Imports: `c3c.exe` `218` (`hle=20`, `host=195`, `unresolved=0`, `70,480` relocs, `145,079` SEH entries, `2` TLS callbacks); `c3fmt.exe` `108` (`hle=15`, `host=89`, `unresolved=0`).
- `c3c.exe --version`: printed `C3 Compiler Version: 0.8.7`, `Backends: LLVM; C`, `LLVM version: 23.1.6`, `LLVM default target: x86_64-pc-windows-msvc` (`exit_code=0`, `hle_calls=324`, `wall=1379.63ms`).
- `c3fmt.exe hello.c3`: formatted `hello.c3` cleanly to stdout (`exit_code=0`, `hle_calls=327`, `wall=372.86ms`).

### 5. `vlang/v` `weekly.2026.50` (MIT, V/C)
- Imports: `189` (`hle=17`, `host=167`, `unresolved=0`, `11,940` relocs, `40,201` SEH entries).
- `version`: printed `V 0.5.3 c5e0272` (`exit_code=0`, `hle_calls=340`, `wall=722.19ms`).

### 6. `google/go-containerregistry` `v0.22.1` (Apache-2.0, Go)
- Imports: `48` (`hle=10`, `host=38`, `unresolved=0`, `50,092` relocs).
- `version`: printed `0.22.1` (`exit_code=0`, `hle_calls=490`, `wall=466.51ms`).
- `--help`: rendered full command listing (`exit_code=0`, `hle_calls=750`, `wall=4041.40ms`).

### 7. `tsenart/vegeta` `v12.13.0` (MIT, Go)
- Imports: `49` (`hle=9`, `host=40`, `unresolved=0`, `50,494` relocs).
- `-version`: printed `Version: v12.13.0`, `Runtime: go1.22.12 windows/amd64` (`exit_code=0`, `hle_calls=1190`, `wall=5312.62ms`).
- `-h`: rendered full CLI usage (`exit_code=0`, `hle_calls=774`, `wall=738.78ms`).

### 8. `oras-project/oras` `v1.5.0` (Apache-2.0, Go)
- Imports: `48` (`hle=10`, `host=38`, `unresolved=0`, `68,460` relocs).
- `version`: printed `Version: 1.5.0`, `Go version: go1.27.4`, `OS/Arch: windows/amd64` (`exit_code=0`, `hle_calls=689`, `wall=2046.79ms`).
- `--help`: rendered full command listing (`exit_code=0`, `hle_calls=672`, `wall=461.92ms`).

### 9. `bazelbuild/buildtools` `v10.3.0` (Apache-2.0, Go)
- Imports: `buildifier.exe` `47` (`hle=10`, `host=37`, `unresolved=0`, `32,524` relocs); `buildozer.exe` `47` (`hle=10`, `host=37`, `unresolved=0`, `30,240` relocs).
- `buildifier.exe -version`: printed `buildifier version: 10.3.0` (`exit_code=0`, `hle_calls=688`, `wall=376.50ms`).
- `buildifier.exe -mode=print_if_changed BUILD.bazel`: reformatted and sorted `srcs` (`a.cc`, `b.cc`) and `deps` (`//alpha:beta`, `//foo:bar`) alphabetically (`exit_code=0`, `hle_calls=901`, `wall=1236.75ms`).
- `buildozer.exe -version`: printed `buildozer version: 10.3.0` (`exit_code=0`, `hle_calls=647`, `wall=382.69ms`).

### 10. `fullstorydev/grpcurl` `v1.9.4` (MIT, Go)
- Imports: `46` (`hle=9`, `host=37`, `unresolved=0`, `155,900` relocs, `31,943` SEH entries).
- `--version`: printed `grpcurl.exe v1.9.4` (`exit_code=0`, `hle_calls=944`, `wall=713.48ms`).
- `-proto demo.proto describe demo.v1.Ping`: parsed `demo.proto` from disk and printed the exact `message Ping` definition (`exit_code=0`, `hle_calls=924`, `wall=612.92ms`).

### 11. `regclient/regclient` `v0.12.0` (Apache-2.0, Go)
- Imports: `48` (`hle=10`, `host=38`, `unresolved=0`, `51,210` relocs).
- `version`: printed `VCSTag: v0.12.0`, `GoVer: go1.27.4`, `Platform: windows/amd64` (`exit_code=0`, `hle_calls=520`, `wall=513.82ms`).
- `--help`: rendered full command listing (`exit_code=0`, `hle_calls=540`, `wall=488.82ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`z3.exe sample_unsat.smt2` (`CxxThrowException`):** `z3.exe` solves `sample_sat.smt2` cleanly (`sat`, `x=23, y=19`) while `sample_unsat.smt2` exits via unhandled `CxxThrowException(.?AVtactic_exception@@)` (`0xe06d7363`), worth inspecting in `crates/al-runtime/` C++ exception unwinding.
2. **`sd-cli.exe` backend discovery timeout:** `human_cpp_batch24` eliminated the `VCOMP140.DLL!_vcomp_reduction_i4` missing-import failure in `ggml-base.dll`, after which `sd-cli.exe --help` / `--version` timed out during startup backend probing under `--no-gpu`.

## Official Archives, Binaries, and SHA-256 Hashes

All downloads and test outputs stayed strictly under `D:\AnotherLayer-cache\tmp-batch24\` (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `z3-5.5.0-x64-win.zip` | 73,833,336 | `973a2821a7df4e4f2df78ca689f8380cad98a7a119f4449f80aa141d6001ee5a` | `https://github.com/Z3Prover/z3/releases/download/z3-5.5.0/z3-5.5.0-x64-win.zip` (MIT) |
| `whisper-bin-x64.zip` | 3,832,432 | `b1514ebc099765e39fa37eb780b92a140a94c86bb0b3b3d98226b38825979732` | `https://github.com/ggml-org/whisper.cpp/releases/download/v1.8.2/whisper-bin-x64.zip` (MIT) |
| `sd-master-43c763e-bin-win-cpu-x64.zip` | 20,744,525 | `ba1d9ba75db7fba989a3e30075b5e6e4dcfecf1f0317585ba68dac2cb82d050a` | `https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1300-43c763e/sd-master-43c763e-bin-win-cpu-x64.zip` (MIT) |
| `vcpkg.exe` | 6,832,480 | `7c4019759e715731e068fe689b91e3c95c0dd2d3e64da80300c0e90cc3ca565b` | `https://github.com/microsoft/vcpkg-tool/releases/download/2026-11-30/vcpkg.exe` (MIT) |
| `c3-windows.zip` | 30,688,169 | `e468785a513925577faa07b34856e3aea0cee7021820ab4f35b220c98722ec63` | `https://github.com/c3lang/c3c/releases/download/v0.8.7/c3-windows.zip` (MIT) |
| `v_windows.zip` | 56,678,111 | `254e1de78ee175b4532ab11c9a623b517f32b0d6e600e490e4442087c2d82bf0` | `https://github.com/vlang/v/releases/download/weekly.2026.50/v_windows.zip` (MIT) |
| `go-containerregistry_Windows_x86_64.tar.gz` | 16,978,582 | `0e073ea8192c3b8442ec8aaf44d53c1050a09084669fae3a6ceb0f2026cf8b21` | `https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Windows_x86_64.tar.gz` (Apache-2.0) |
| `vegeta_12.13.0_windows_amd64.zip` | 4,463,961 | `421362edb7c8e1b97db9faf43806d2a8850067afc97c2f1bf9bc5cdcdfc9c0b6` | `https://github.com/tsenart/vegeta/releases/download/v12.13.0/vegeta_12.13.0_windows_amd64.zip` (MIT) |
| `oras_1.5.0_windows_amd64.zip` | 6,792,393 | `251dd31946534b14b771f965ec96ebe6547e8e07d85a232754ce3ff9e966a643` | `https://github.com/oras-project/oras/releases/download/v1.5.0/oras_1.5.0_windows_amd64.zip` (Apache-2.0) |
| `buildifier-windows-amd64.exe` | 10,475,008 | `65e88c94e1c332d7db7853f8c6e017af70970d732eaa0df5062af4e2992fbab3` | `https://github.com/bazel-contrib/buildtools/releases/download/v10.3.0/buildifier-windows-amd64.exe` (Apache-2.0) |
| `buildozer-windows-amd64.exe` | 10,007,552 | `cd3c8dbf3f9cec1ad8fd8883044a32641e9f5827982937b0b6a109fdae9ddada` | `https://github.com/bazel-contrib/buildtools/releases/download/v10.3.0/buildozer-windows-amd64.exe` (Apache-2.0) |
| `grpcurl_1.9.4_windows_x86_64.zip` | 10,257,221 | `412dbe98dc6f3fddfbdc15db061768495d3b4c6ee24de998c83c36f79857680d` | `https://github.com/fullstorydev/grpcurl/releases/download/v1.9.4/grpcurl_1.9.4_windows_x86_64.zip` (MIT) |
| `regctl-windows-amd64.exe` | 13,188,096 | `ce7eade7d92ffe64ebf1d33fc209fd7c097f2bf9da392b48d68b2c8487166bea` | `https://github.com/regclient/regclient/releases/download/v0.12.0/regctl-windows-amd64.exe` (Apache-2.0) |
| `cvc5-Win64-x86_64-static.zip` (excluded: LGPLv3 deps) | 48,313,703 | `0a7a62acbe96f09834ff1b537594a7d459ad96db0cd722eaf85456515ad80043` | `https://github.com/cvc5/cvc5/releases/download/cvc5-1.5.0/cvc5-Win64-x86_64-static.zip` (BSD-3 + LGPLv3 libs) |

### Key Extracted Binaries

- `z3.exe` (`19,228,160` B): `565ceabcee90547659368f9a929c6e66a1d42eb194f400eecf6c75daf3ced261`
- `whisper-cli.exe` (`481,280` B): `dc1648751878e91acb5cfaa69bd85cff64ede44497a108844ad9d4f106cb14e8`
- `whisper-bench.exe` (`20,992` B): `60ab6802d54faad25cce00bdb0b6fbf2b15f8a27af40ea1a379f326f4b6a2aff`
- `whisper.dll` (`483,840` B): `4155edb6868810b56423cb0089fee85f4e8739fb86053b269f4e7c6350ec61ff`
- `ggml.dll` (`67,584` B): `4f681cca3014879e623b9b44f69b0864a9ddd530c32ce05c106105f4eec0897a`
- `ggml-cpu.dll` (`603,648` B): `91240f9a352783312430e3b5d816621675afd2dfb9df28161bea235c4b7f1ce3`
- `vcpkg.exe` (`6,832,480` B): `7c4019759e715731e068fe689b91e3c95c0dd2d3e64da80300c0e90cc3ca565b`
- `c3c.exe` (`78,042,624` B): `8af91960cd37c923be92ea944dc2c51af2c38d62b19378fa9286847d06f65c6f`
- `c3fmt.exe` (`1,614,848` B): `03573cc9a86c2e2f5f5593cce96c799e40d53b551792c95c35edc2a828259a0b`
- `v.exe` (`20,174,848` B): `9d7b4bb3c68d8b3fa61b921fd51f906a503a4ee2d9e9081eea949debcb6fa4f5`
- `crane.exe` (`12,295,168` B): `e22e47202cece45d09fe92919bdb683f56f548d360cb96f6a852defd965c935d`
- `vegeta.exe` (`11,425,280` B): `947256b90632280a2d13edfc5eaf516a2bd67d74b127ff55e0acf0dcde50c686`
- `oras.exe` (`17,249,792` B): `53b708e60e905dcce89d13f2a2be68569b06cf1d958ee0da02ce48c2877d786e`
- `grpcurl.exe` (`31,934,976` B): `28e4e948f182501dfd87be6edc76c5a50ef8166ec36c351292461315845b5de7`
- `regctl.exe` (`13,188,096` B): `ce7eade7d92ffe64ebf1d33fc209fd7c097f2bf9da392b48d68b2c8487166bea`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-hle --lib -j 4 -- -D warnings`: passed (`0` code warnings).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle -j 4 --lib human_cpp_batch24`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --lib -j 2 -- -D warnings`: passed (`0` warnings).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch24`: passed (`5 passed; 0 failed; 0 ignored; 0.10s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.04s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-816`: passed (`1728` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-816`: passed (`48` progress/trace files validated).
