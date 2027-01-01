# Entry #876: M12 Batch 36 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry876-m12-batch36-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **3 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch36.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`), unlocking 100% Linux HLE import coverage across **18 C++ EDA and LLVM hardware compiler binaries** plus unblocking the CRT import on a companion C++ imaging wrapper:

- `llvm/circt` `firtool-1.166.1` (`Apache-2.0 WITH LLVM-exception`, C++/LLVM hardware compiler suite): **`?set_new_handler@std@@YAP6AXXZP6AXXZ@Z` unlocked all 7 blocked tools** (`circt-opt.exe`, `circt-reduce.exe`, `circt-synth.exe`, `circt-test.exe`, `circt-verilog.exe`, `firtool.exe`, `om-linker.exe`), joining `circt-translate.exe` and `domaintool.exe` so **all 9/9 binaries exited `0` (`crt_exit`, `hle_errors=0`)**. Executed a full two-stage Windows C++/LLVM EDA pipeline live on Linux: `firtool.exe` compiled FIRRTL 4.0.0 `adder.fir` to SystemVerilog `adder_out.sv` (`160` B, `19,277` HLE calls), and `circt-verilog.exe` compiled `adder_out.sv` to CIRCT HW/Comb MLIR (`34,589` HLE calls, `exit_code=0`).
- `chipsalliance/verible` `v0.0-4318-g18044dc8` (`Apache-2.0`, Google C++ SystemVerilog EDA suite): **`__dstbias` unlocked all 11/11 tools** (`verible-verilog-lint.exe`, `verible-verilog-format.exe`, `verible-verilog-syntax.exe`, `verible-verilog-obfuscate.exe`, `verible-verilog-preprocessor.exe`, `verible-verilog-project.exe`, `verible-verilog-ls.exe`, `verible-verilog-diff.exe`, `verible-patch-tool.exe`, `verible-verilog-kythe-extractor.exe`, `verible-verilog-kythe-kzip-writer.exe`), all moving from `unresolved=1` to `unresolved=0` and exiting `0` (`crt_exit`, `hle_errors=0`) on `--version`.
- `DeadSix27/waifu2x-converter-cpp` `v5.3.4` (`MIT`, C++ OpenCV/FMA image upscaler companion `w2xcr.exe`): **`_wsplitpath` eliminated the missing UCRT filesystem import**, moving `w2xcr.exe` to `101/108` (`93.5%`, remaining 7 symbols are side-by-side `w2xc.dll` exports).

It live-verifies **18 strictly permissive (MIT / Apache-2.0 / BSD-2-Clause / CC0-1.0)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-35, unpacked strictly inside `/tmp/m12_batch36/` in WSL and removed completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C/ASM, C++/LLVM, C++ EDA/SystemVerilog, C++/OpenCV, GHC/Haskell/C, Go, Go + CGO SQLite, Rust MinGW-GNU, and Rust MSVC. Every passing run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `llvm/circt` `firtool-1.166.1` (`Apache-2.0 WITH LLVM-exception`, C++/LLVM hardware compiler, 9 tools): **unlocked 7/9 -> 9/9**, real `firtool.exe` FIRRTL->SystemVerilog + `circt-verilog.exe` SystemVerilog->MLIR (`exit_code=0`)
2. `chipsalliance/verible` `v0.0-4318-g18044dc8` (`Apache-2.0`, Google C++ SystemVerilog EDA suite, 11 tools): **unlocked 0/11 -> 11/11** (`exit_code=0` on `--version`)
3. `Netflix/vmaf` `v3.2.1` (`BSD-2-Clause`, C/ASM video quality metric): real `psnr` + `float_ssim` + `vmaf` scoring on 64x64 Y4M video writing `vmaf_out.json` (`4,210` B, `exit_code=0`, `15,608` HLE calls)
4. `MikePopoloski/slang` `v12.3` (`MIT`, C++ SystemVerilog compiler): real compilation and JSON AST output `slang_ast.json` (`5,439` B, `0 errors, 0 warnings`, `exit_code=0`)
5. `DeadSix27/waifu2x-converter-cpp` `v5.3.4` (`MIT`, C++ OpenCV/FMA image upscaler): `--version`, `--list-processor` (CPU FMA detection), `--list-supported-formats` (OpenCV formats, `exit_code=0`), plus `w2xcr.exe` UCRT `_wsplitpath` unlock
6. `koka-lang/koka` `v3.2.9` (`Apache-2.0`, GHC/Haskell/C language compiler, `79.3 MB`, `584,920` relocs): `--version` (`exit_code=0`, `crt_exit`, `2,149` HLE calls)
7. `BLAKE3-team/BLAKE3` `1.8.9` (`CC0-1.0 OR Apache-2.0`, C/ASM/Rust hash CLI): matched official empty-input BLAKE3 vector byte-for-byte + hashed `hello.txt` (`exit_code=0`)
8. `visioncortex/vtracer` `1.1.0` (`MIT`, Rust raster-to-SVG vectorizer): vectorized 64x64 `sample.png` to valid bezier `traced.svg` (`729` B, `exit_code=0`, `5,192` HLE calls)
9. `amacneil/dbmate` `v2.39.0` (`MIT`, Go + CGO SQLite migration tool): real SQLite migration creating `items` and `schema_migrations`, verified directly with Python `sqlite3` (`exit_code=0`, `1,734` HLE calls)
10. `dathere/qsv` `30.0.0` (`MIT`, Rust MinGW-GNU CSV toolkit `qsvlite.exe`): `stats data.csv` (`sum=99`, `mean=19.8`) + `sort -R -N -s score data.csv` (`exit_code=0`, `147,783` HLE calls)
11. `01mf02/jaq` `v3.3.0` (`MIT`, Rust jq JSON processor): `'map(.v) | add' items.json` -> `47` (`exit_code=0`)
12. `quarylabs/sqruff` `v0.45.0` (`Apache-2.0`, Rust SQL linter/formatter): `lint query.sql` (8 `LT01` findings, `exit_code=1` as documented) + in-place `fix query.sql` (`exit_code=0`)
13. `rvben/rumdl` `v0.5.0` (`MIT`, Rust Markdown linter/formatter): `check doc.md` (3 issues: `MD041`, `MD018`, `MD012`, `exit_code=1` as documented) + in-place `fmt doc.md` (`exit_code=0`)
14. `astral-sh/ty` `1.5.0` (`MIT`, Rust Python type checker): `check ok.py` (`All checks passed!`, `exit_code=0`, `128,675` HLE calls) + `check bad.py` (`invalid-argument-type`, `exit_code=1` as documented)
15. `pemistahl/grex` `v1.4.6` (`Apache-2.0`, Rust regex synthesizer): `-f words.txt` -> `^(?:ca[brt]|dog)$` (`exit_code=0`)
16. `errata-ai/vale` `v3.33.2` (`MIT`, Go prose linter): `--version` and `--help` (`exit_code=0`)
17. `JanDeDobbeleer/oh-my-posh` `v33.7.0` (`MIT`, Go prompt engine): `--version` and `print primary` (`exit_code=0`)
18. `F1bonacc1/process-compose` `v1.130.0` (`Apache-2.0`, Go process orchestrator): `version` (`exit_code=0`)

Additional verified Batch 36 tools (`securego/gosec`, `OJ/gobuster`, `ktr0731/evans`, `Canop/broot`, `vi/websocat`, `orf/gping`, `rs/curlie`, `codesenberg/bombardier`) and skipped/follow-up probes (`nginx`, `Real-ESRGAN-ncnn-vulkan`, `rife-ncnn-vulkan`, `qsv.exe`, `volta.exe`) are recorded below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch36.rs`)

Implemented **3 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-time-l1-1-0.dll`) (1 export):**
  - `__dstbias`: returns a pointer to a process-wide writable `AtomicI32` initialized to `-3600` (LLP64 `long` is 32-bit `i32`, matching Microsoft UCRT docs). Unlocks all 11 `chipsalliance/verible` C++ SystemVerilog tools (`258/259` -> `259/259`).
- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-filesystem-l1-1-0.dll`) (1 export):**
  - `_wsplitpath`: delegates to `gui_apps_batch9::hle_wsplitpath_s` using Windows SDK `<stdlib.h>` max capacities (`_MAX_DRIVE=3`, `_MAX_DIR=256`, `_MAX_FNAME=256`, `_MAX_EXT=256`, or `0` when an output pointer is null). Eliminates the missing UCRT import from `w2xcr.exe`.
- **`msvcp140.dll` (1 export):**
  - `?set_new_handler@std@@YAP6AXXZP6AXXZ@Z`: atomically swaps a process-wide `AtomicUsize` handler slot and returns the previous handler pointer, matching ISO C++ `[set.new.handler]` and MSVC x64 `msvcp140.dll`. Unlocks all 7 remaining `llvm/circt` tools (`circt-opt.exe`, `circt-reduce.exe`, `circt-synth.exe`, `circt-test.exe`, `circt-verilog.exe`, `firtool.exe`, `om-linker.exe`).

## Live-Verified Batch 36 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `llvm/circt` `firtool-1.166.1` (Apache-2.0 WITH LLVM-exception, C++/LLVM hardware compiler)
- **Unlocked by Batch 36:** `MSVCP140.dll!?set_new_handler@std@@YAP6AXXZP6AXXZ@Z` unblocked 7 tools (`circt-opt.exe` `7,456` HLE calls, `circt-reduce.exe` `237`, `circt-synth.exe` `276`, `circt-test.exe` `350`, `circt-verilog.exe` `3,469`, `firtool.exe` `2,416`, `om-linker.exe` `173`), joining `circt-translate.exe` (`3,214`) and `domaintool.exe` (`103`). All 9/9 exited `0` (`crt_exit`, `hle_errors=0`) on `--version`.
- **Functional FIRRTL to SystemVerilog compilation:** `firtool.exe adder.fir -o adder_out.sv` emitted valid `adder_out.sv` (`160` B, `assign sum = {1'h0, a} + {1'h0, b};`, SHA-256 `a97c80b9f68673f0d4daa1a5b7121637540c5da1130a75e04cb9984365450ec4`, `exit_code=0`, `233/233` imports, `hle_calls=19,277`, `wall=263.19ms`).
- **Functional SystemVerilog to CIRCT MLIR compilation:** `circt-verilog.exe adder_out.sv` compiled the generated Verilog into `hw.module @Adder` with `comb.concat` and `comb.add` (`exit_code=0`, `353/353` imports, `hle_calls=34,589`, `hle_errors=0`).

### 2. `chipsalliance/verible` `v0.0-4318-g18044dc8` (Apache-2.0, Google C++ SystemVerilog EDA suite)
- **Unlocked by Batch 36:** `api-ms-win-crt-time-l1-1-0.dll!__dstbias` resolved the single missing import across all 11 tools (`unresolved=0`). All 11 exited `0` (`crt_exit`, `hle_errors=0`) on `--version`: `verible-patch-tool.exe` (`165` HLE calls), `verible-verilog-diff.exe` (`129`), `verible-verilog-format.exe` (`302`), `verible-verilog-kythe-extractor.exe` (`1,600`), `verible-verilog-kythe-kzip-writer.exe` (`1,306`), `verible-verilog-lint.exe` (`1,145`), `verible-verilog-ls.exe` (`1,277`), `verible-verilog-obfuscate.exe` (`147`), `verible-verilog-preprocessor.exe` (`171`), `verible-verilog-project.exe` (`187`), and `verible-verilog-syntax.exe` (`1,119`).
- Note: `verible-verilog-lint.exe --helpfull` printed `4,043` bytes of usage via `crt_exit` (`exit_code=1` as documented for `--helpfull`), while file-input runs are recorded under Follow-Up Findings.

### 3. `Netflix/vmaf` `v3.2.1` (BSD-2-Clause, C/ASM video quality metric)
- `vmaf.exe --version`: printed `f85a8536` (`exit_code=0`, `162/162` imports, `hle_calls=19`, `wall=51.77ms`).
- **Functional video quality scoring:** `vmaf.exe -r ref.y4m -d dist.y4m --feature psnr --feature float_ssim --json -o vmaf_out.json` computed real metrics on 64x64 2-frame Y4M input (`psnr_y: 18.014042`, `float_ssim: 0.922020`, `integer_adm2: 0.607594`, `integer_vif_scale0: 0.732031`, `vmaf: 2.785717`), writing `vmaf_out.json` (`4,210` B, SHA-256 `243e639de1f9ff6b10b0b28593a98af00910eebd9b8260efe90584968c3eab0d`, `exit_code=0`, `crt_exit`, `hle_calls=15,608`, `wall=103.49ms`).

### 4. `MikePopoloski/slang` `v12.3` (MIT, C++ SystemVerilog compiler)
- `slang.exe --version`: printed `slang version 12.3.0+2613558e2` (`exit_code=0`).
- **Functional SystemVerilog compilation:** `slang.exe --ast-json slang_ast.json adder.sv` reported `Build succeeded: 0 errors, 0 warnings` and emitted `slang_ast.json` (`5,439` B, SHA-256 `a75e81d0a7d7569bdb2fe50ba69889932fd4a1c573057f5213c2c29e75511192`, `exit_code=0`, `137/137` imports, `hle_calls=412`, `wall=97.13ms`).

### 5. `DeadSix27/waifu2x-converter-cpp` `v5.3.4` (MIT, C++ OpenCV/FMA image upscaler)
- `waifu2x-converter-cpp.exe --version`: printed `5.3.4 (master-27ad20e)` (`exit_code=0`).
- `waifu2x-converter-cpp.exe --list-processor`: detected `13th Gen Intel(R) Core(TM) i7-13700F (FMA): num_core=24` (`exit_code=0`, `hle_calls=9,264`, `dyn_load=23`, `dyn_proc=122`).
- `waifu2x-converter-cpp.exe --list-supported-formats`: printed OpenCV format matrix (`PNG`, `JPG`, `WEBP`, `EXR`, `HDR`, `TIFF`, `exit_code=0`).
- Companion `w2xcr.exe`: `_wsplitpath` moved import coverage from `100/108` (`unresolved=8`) to `101/108` (`93.5%`, remaining 7 are side-by-side `w2xc.dll`).

### 6. `koka-lang/koka` `v3.2.9` (Apache-2.0, GHC/Haskell/C language compiler)
- `koka.exe --version`: printed `Koka 3.2.9, 05:29:04 Sep 18 2026 (ghc release version)` (`exit_code=0`, `crt_exit`, `436/436` imports, `584,920` relocs, `hle_calls=2,149`, `wall=420.86ms`).

### 7. `BLAKE3-team/BLAKE3` `1.8.9` (CC0-1.0 OR Apache-2.0, C/ASM/Rust hash CLI)
- `b3sum_windows_x64_bin.exe empty.bin`: matched official BLAKE3 empty-input test vector byte-for-byte (`af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262`, `exit_code=0`).
- `b3sum_windows_x64_bin.exe hello.txt`: printed `9e76b548e4bb870cb17af2550e031d3edabd95cfbe1ce0affbec8e38276f8f11  hello.txt` (`exit_code=0`, `109/109` imports, `hle_calls=2,661`, `wall=42.59ms`).

### 8. `visioncortex/vtracer` `1.1.0` (MIT, Rust raster-to-SVG vectorizer)
- `vtracer.exe --input sample.png --output traced.svg`: printed `Conversion successful.` and emitted valid bezier SVG `traced.svg` (`729` B, SHA-256 `1c10725dd067404202a3fb16bdb3467361b8265ccfddebd4762085455c3b246e`, `exit_code=0`, `crt_exit`, `109/109` imports, `hle_calls=5,192`, `wall=72.17ms`).

### 9. `amacneil/dbmate` `v2.39.0` (MIT, Go + CGO SQLite migration tool)
- `dbmate-windows-amd64.exe --version` and `--help`: printed `dbmate version 2.39.0` (`exit_code=0`, `153/153` imports, `160,166` relocs).
- **Functional SQLite migration:** `dbmate-windows-amd64.exe --url sqlite:test.sqlite3 --migrations-dir migrations --no-dump-schema up` created `test.sqlite3` (`16,384` B, SHA-256 `1f6aa0d041829ea774c218581ff31c09efcc7203d9c1ff57f1c40ebfbbd14f1f`, `exit_code=0`, `hle_calls=1,734`, `wall=275.65ms`). Verified directly with Python `sqlite3`: `items = [(1, 'anotherlayer')]`, `schema_migrations = [('20270101000000',)]`.

### 10. `dathere/qsv` `30.0.0` (MIT, Rust MinGW-GNU CSV toolkit)
- `qsvlite.exe --version`: printed `qsvlite 30.0.0` (`exit_code=0`, `324/324` imports, `79,364` relocs, `hle_calls=32,585`).
- **Functional CSV analytics:** `qsvlite.exe stats data.csv` computed `score` stats (`sum=99`, `min=7`, `max=42`, `mean=19.8`, `exit_code=0`, `hle_calls=147,783`, `wall=600.04ms`), and `sort -R -N -s score data.csv` sorted rows descending (`42, 25, 15, 10, 7`, `exit_code=0`, `hle_calls=64,077`).

### 11. `01mf02/jaq` `v3.3.0` (MIT, Rust jq JSON processor)
- `jaq-x86_64-pc-windows-msvc.exe 'map(.v) | add' items.json`: computed `47` (`exit_code=0`, `crt_exit`, `176/176` imports, `hle_calls=163`, `wall=84.34ms`).

### 12. `quarylabs/sqruff` `v0.45.0` (Apache-2.0, Rust SQL linter/formatter)
- `sqruff.exe lint query.sql`: detected 8 `LT01` spacing issues (`exit_code=1` as documented, `147/147` imports, `157,857` SEH entries, `hle_calls=2,062`).
- **Functional SQL formatting:** `sqruff.exe fix query.sql` rewrote `query.sql` in place to `select a, b from users where id = 1 and active = true;\n` (`55` B, SHA-256 `2505560ba9a66510318e05646cb48b4015006eaffcc1d0caf9ee6f482be1a2e8`, `exit_code=0`, `hle_calls=2,087`).

### 13. `rvben/rumdl` `v0.5.0` (MIT, Rust Markdown linter/formatter)
- `rumdl.exe check doc.md`: detected 3 issues (`MD041`, `MD018`, `MD012`, `exit_code=1` as documented, `198/198` imports, `hle_calls=2,099`).
- **Functional Markdown formatting:** `rumdl.exe fmt doc.md` fixed `#Title` -> `# Title` and collapsed duplicate blank lines (`86` B, SHA-256 `d45c8d72a1cf9c3e94c39d409b128977d677991d8814c3003bf0dd3ff09a76eb`, `exit_code=0`).

### 14. `astral-sh/ty` `1.5.0` (MIT, Rust Python type checker)
- `ty.exe --version`: printed `ty 1.5.0 (0942e1bcb 2026-12-17)` (`exit_code=0`, `155/155` imports, `89,853` SEH entries).
- **Functional Python type checking:** `ty.exe check ok.py` printed `All checks passed!` (`exit_code=0`, `hle_calls=128,675`, `wall=808.10ms`), and `ty.exe check bad.py` reported `error[invalid-argument-type]` (`Expected int, found Literal["nope"]`, `exit_code=1` as documented, `hle_calls=157,013`).

### 15. `pemistahl/grex` `v1.4.6` (Apache-2.0, Rust regex synthesizer)
- `grex.exe -f words.txt`: synthesized `^(?:ca[brt]|dog)$` (`exit_code=0`, `crt_exit`, `94/94` imports, `hle_calls=4,593`, `wall=62.09ms`).

### 16. `errata-ai/vale` `v3.33.2` (MIT, Go prose linter)
- `vale.exe --version` and `--help`: printed `vale version 3.33.2` and full usage (`exit_code=0`, `50/50` imports, `hle_calls=1,570`).

### 17. `JanDeDobbeleer/oh-my-posh` `v33.7.0` (MIT, Go prompt engine)
- `posh-windows-amd64.exe --version` and `print primary`: printed `33.7.0` and rendered Powerline prompt glyphs (`exit_code=0`).

### 18. `F1bonacc1/process-compose` `v1.130.0` (Apache-2.0, Go process orchestrator)
- `process-compose.exe version`: printed `Process Compose` version info (`exit_code=0`).

### Additional Verified CLI Tools (Bonus Runs, `exit_code=0`)

- `securego/gosec` `v2.31.0` (`Apache-2.0`, Go AST security scanner, `106.2 MB`, `425,996` relocs): `-version` (`exit_code=0`, `48/48` imports, `hle_calls=1,290`).
- `OJ/gobuster` `v3.8.2` (`Apache-2.0`, Go CLI): `--help` (`exit_code=0`, `46/46` imports, `hle_calls=426`).
- `ktr0731/evans` `v0.10.11` (`MIT`, Go gRPC client): `--version` (`exit_code=0`).
- `Canop/broot` `v1.64.0` (`MIT`, Rust MinGW-GNU tree navigator): `--version` and `--help` (`exit_code=0`, `244/244` imports, `hle_calls=13,426`).
- `vi/websocat` `v1.14.2` (`MIT`, Rust MinGW-GNU WebSocket CLI): `--version` and `--help` (`exit_code=0`, `187/187` imports, `hle_calls=4,396`).
- `orf/gping` `gping-v1.21.0` (`MIT`, Rust ping graph): `--version` (`exit_code=0`).
- `rs/curlie` `v1.8.2` (`MIT`, Go HTTP CLI): `--help` (`exit_code=0`).
- `codesenberg/bombardier` `v2.0.2` (`MIT`, Go HTTP bench): `--version` (`exit_code=0`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`chipsalliance/verible` file parsing (`SignalFault`):** All 11 Verible tools resolve `100%` of imports and exit `0` on `--version` (and `verible-verilog-lint.exe --helpfull` emits `4,043` B of help), while file inputs (`adder.sv`) fault (`exit_code=3221225477`, `SignalFault`) after `323`-`1,096` HLE calls (`hle_errors=0`). Needs focused exception/runtime debugging outside `human_cpp_batch36`.
2. **`DeadSix27/waifu2x-converter-cpp` CPU upscale:** `--version`, `--list-processor`, and `--list-supported-formats` exit `0`, while actual image scaling throws `No openCL handle found, is libOpenCL installed?` (`RaiseException` `3765269347`) and companion `w2xcr.exe` timed out waiting on its loop/wrapper (`7` unresolved `w2xc.dll` imports).
3. **`dathere/qsv` full `qsv.exe` (`207 MB`):** Links dynamically to external `libstdc++-6.dll` (`47` unresolved C++ libstdc++ symbols), whereas `qsvlite.exe` (`31 MB`) runs at `100%` import coverage.
4. **`xinntao/Real-ESRGAN-ncnn-vulkan` `v0.2.0` & `nihui/rife-ncnn-vulkan` `20221029`:** Older 2021-2022 builds statically import 67 `vulkan-1.dll` symbols directly (matching the `realcugan`/`srmd` finding in Entry #869).
5. **`nginx` `1.31.11`:** Official Windows release binary `nginx.exe` is 32-bit PE32 (`mach=0x14c`), so it was skipped.
6. **`volta-cli/volta` `v2.0.2`:** Hardlink dispatch invokes `volta-migrate.exe` and exits `7` awaiting `C:\Users\AnotherLayer\AppData\Local\...`.
7. **`securego/gosec` scan mode:** Requires `go.exe` on guest `PATH` to load packages (`-version` exited `0`).
8. **Duplicate-check exclusions:** `AcademySoftwareFoundation/MaterialX`, `projectdiscovery/httpx`, and `projectdiscovery/subfinder` were excluded from the Batch 36 list because they were already verified in Batches 29 and 30 (`0847`, `0853`).

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch36/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `firrtl-bin-windows-x64.zip` | 51,268,972 | `34453bbcb2146b2790b1c69288dc4cfc5fc233ef1943c7c7246d8931d3ef2737` | Apache-2.0 WITH LLVM-exception |
| `verible-v0.0-4318-g18044dc8-win64.zip` | 6,862,823 | `6fcb359b9bfde0c2c0a4ccc5e13a4eb0529cc7aecba70face15f87c16a10e812` | Apache-2.0 |
| `vmaf.exe` | 4,479,746 | `62d3a34f60edce516a97c5eed670f66bea903999d1139c1696fdb6ab22988217` | BSD-2-Clause |
| `slang-windows-x86_64.zip` | 2,384,414 | `f8498bc992e2204d0d73c809b2d30ec2d14a6e00f3e1e9ed4897fd5ff54a7612` | MIT |
| `waifu2x-converter-cpp-win64_v534.zip` | 34,210,212 | `3cbe2bc406f0251e624d61634aa5d306fb1e073d06675904665f5bc1ac74c8e8` | MIT |
| `koka-v3.2.9-windows-x64.tar.gz` | 87,105,478 | `dabee57131f1ddc8eb23282f10f43bfd9dc386803a46f4ff357ccf65fe98ea74` | Apache-2.0 |
| `b3sum_windows_x64_bin.exe` | 1,020,416 | `0c38bcc3dd1ead6a421bec85718216c542bd347c22bd00dde9972760f84ab9d1` | CC0-1.0 OR Apache-2.0 |
| `vtracer-x86_64-pc-windows-msvc.zip` | 1,039,903 | `35be4cefa831da55f9c32327ac633f2596f59810cf6e6aa942f89df1f494204e` | MIT |
| `dbmate-windows-amd64.exe` | 34,376,704 | `749b5263f0abd2c7767413890f58c1712ab450558fd8c09a9f9f4affb958398a` | MIT |
| `qsv-30.0.0-x86_64-pc-windows-gnu.zip` | 140,125,567 | `461b93467c8f60407a3714e754f319c6a179a226734fe6a38be0b529930fdd27` | MIT |
| `jaq-x86_64-pc-windows-msvc.exe` | 4,957,184 | `99fa73bc6dd5fbcd7108fe4a45e48b5815562740e741d03c6ea9717c969d9cad` | MIT |
| `sqruff-windows-x86_64.zip` | 10,014,352 | `19700c9ca083354080b998287db06a067a44aea884361e7779f16be23d20fc37` | Apache-2.0 |
| `rumdl-v0.5.0-x86_64-pc-windows-msvc.zip` | 11,436,669 | `c2da1f27c39135ebc71a2922a811e9a3d86c8845d0fa84c1dce48d5d5440373e` | MIT |
| `ty-x86_64-pc-windows-msvc.zip` | 15,869,431 | `6178f2e7631fff8021a6cdcb89a0720ea5139c73a90c765988e75d6fbba5da41` | MIT |
| `grex-v1.4.6-x86_64-pc-windows-msvc.zip` | 1,029,901 | `7691dbb8e46339a15d8362b79b2456f508266cf00a55fe685ed69a6259577485` | Apache-2.0 |
| `vale_3.33.2_Windows_64-bit.zip` | 14,230,733 | `ea161253a39e6a05c4d2fe3989a55e6a7b65248db5e4efff6eb2dfe53a915bb5` | MIT |
| `posh-windows-amd64.exe` | 15,138,568 | `7ac9d3665fd4f65d180eb6cad8281ee2344664498000fbdfec67f9f3706ba359` | MIT |
| `process-compose_windows_amd64.zip` | 17,380,285 | `295ff33e891c010c7236e45939df8a53e3acda6f46017a9e1f44ac6ccbebe34e` | Apache-2.0 |
| `gosec_2.31.0_windows_amd64.tar.gz` | 38,534,302 | `1361d3587702ae62709432e29258198e74802f104aca568de3f85e89e8344f32` | Apache-2.0 |
| `gobuster_Windows_x86_64.zip` | 3,944,853 | `677abe8e56c5455804225ad2264dc6e9981e99673ef3ccd6a2fa2af8a2e92aba` | Apache-2.0 |
| `evans_windows_amd64.tar.gz` | 12,540,152 | `064f455ec597d359e4c00448770f5eb237e4ab029e230cc4cd64d63751447e97` | MIT |
| `broot-v1.64.0-x86_64-pc-windows-gnu.zip` | 7,234,073 | `432d2b591fc6cda11f282e1158c76c7dc85b32f6d0ab066065897f517ccb45d7` | MIT |
| `websocat.x86_64-pc-windows-gnu.exe` | 1,950,720 | `90797ce63356c5d2acb2e295c62642d8d28e86dd12908eaa5c3d254370036acd` | MIT |
| `gping-Windows-msvc-x86_64.zip` | 1,165,727 | `0de92fab46f4de8ac63f6d3247e9426bf430fae08d231bb513987dc7ea5b331d` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `firtool.exe` (`12,234,752` B): `7329f76bf353d7990c528bc3a31c70a156bcdb7af903b9ca95fa5fcd87ca1095`
- `circt-verilog.exe` (`16,791,552` B): `ae569a7f4704207b9d91c3adab4271ece570c9e8098b3e70b33da55b87aa4d70`
- `circt-opt.exe` (`29,688,320` B): `d70c46ee232e28fe8bed5061d2b5ec1f1e49b356e00073e6b1787caf2e3f1eed`
- `circt-translate.exe` (`15,819,776` B): `12ce22f3a14ac267820d52a3da17bebb01ea6b9cbb7ae35128423591c76fdd9c`
- `domaintool.exe` (`12,829,184` B): `c5dcd5c295506d3155055270e055715b5a71889044dcd0a26ab3d26433bc0417`
- `circt-reduce.exe` (`17,837,568` B): `ad7f7d74a068cafe27e0a02ae31cea9fb4982c8e4996937b7d9136c8123b0667`
- `circt-synth.exe` (`7,342,592` B): `f1b8007600cd5d5fbf4470c37610af03687e2a1315b411e50b100f1c501a96db`
- `circt-test.exe` (`18,034,688` B): `09a84df85d0b5cde1e25631d879cd920dc591f2020362a69e3efe5e88e9bee62`
- `om-linker.exe` (`5,092,352` B): `68d9bf26638fc1bd73c928fc5e9d65cf41481ec3c8b7a9addd79fe04e7ada59a`
- `verible-verilog-lint.exe` (`1,909,248` B): `966cd21b95110f25aca9d7e2033e6c04e11902a8ee36c61a379d5a6af5a026b7`
- `verible-verilog-format.exe` (`1,700,864` B): `1303582b81f08f6698144138cc137aa2f762ac8d84a2f61487601b923aa445e9`
- `verible-verilog-syntax.exe` (`1,797,632` B): `93cc0a525439988d46e8da77808b688bbd0ecadf4d30df140b24f50688ea8176`
- `verible-verilog-obfuscate.exe` (`1,102,848` B): `8a08a74843dd4e52a9b97aeb3fee0819b561f7200896cb0dd384ecc5229c92f6`
- `slang.exe` (`5,563,168` B): `f2de181f6a2543964428d416efdb33398165b3039efdfd500745fb0be0469d45`
- `waifu2x-converter-cpp.exe` (`487,424` B): `a53c6ff0779469c36e5d0ea19072ea059fbe87c9a3a748d6022b0ff5df9068aa`
- `w2xcr.exe` (`20,992` B): `6ace511b92d996e7e8c8f9b8dfe5ee1206d559ea889444307041eb448a12e1ad`
- `koka.exe` (`79,318,528` B): `6a32631a9d86bf3b0b8c9d3cd4791a4acbc4185cc13ae85e3a001708364ed87a`
- `vtracer.exe` (`2,577,920` B): `b0dc8530aca2fa3cf82e533e190996169b8d76dd22e515e993f14cce21ed8f17`
- `qsvlite.exe` (`31,101,952` B): `e0cdd89bf97d941c2f7e54565b07773dfc7681733d6d54a8f154bc3a7b8e41ca`
- `sqruff.exe` (`45,214,720` B): `fb683b940a22f4e6ace7829888d2fd115fca3d90a5ac4a52defe8a160b86a4b9`
- `rumdl.exe` (`29,811,712` B): `5c58407ccbe9dc97481087052a37302ba252280dfb01caae606243700ba50923`
- `ty.exe` (`37,712,688` B): `134fb89ae313c11d29419e2376c3deebf85a73d48be8808a5af1a04daa3073fc`
- `vale.exe` (`33,540,096` B): `a3b2e780c722a4858684cbb88fb2f389c75b756fcce234be7881d9e08643a5cb`
- `gosec.exe` (`106,180,096` B): `27badedf24e1ef40477f9381b60a75a5b2bd54970784e98cb9c3b639f6c54529`
- `gobuster.exe` (`9,985,024` B): `25bd7bbefb7e61f9aaddceed3a51deca1646aeb87465f0797910949f17da53d1`
- `grex.exe` (`2,830,336` B): `dc5f833cc45b443eb642a29900550176b07fa54fb80be5f90b696ddcd99df893`
- `broot.exe` (`15,090,688` B): `62959a72f0bdc50e96f1428d0218911e52d8ec89f9b4986a42fe89b3ca623077`
- `process-compose.exe` (`49,047,040` B): `ccc845e9184ba8d2e059c1e44e747c758e15acbe55a77e222fde0ad2c835d6ee`
- `evans.exe` (`24,513,536` B): `230469a2774460da57c9cd4bc08ca361727d4954e92164d91cb3a920a0000237`
- `gping.exe` (`3,011,072` B): `9b14228226fc2ffef8b793786c2f99046001e10d3cf7cffebb2589082bb9c18c`
- `work/adder_out.sv` (`160` B): `a97c80b9f68673f0d4daa1a5b7121637540c5da1130a75e04cb9984365450ec4`
- `work/vmaf_out.json` (`4,210` B): `243e639de1f9ff6b10b0b28593a98af00910eebd9b8260efe90584968c3eab0d`
- `work/slang_ast.json` (`5,439` B): `a75e81d0a7d7569bdb2fe50ba69889932fd4a1c573057f5213c2c29e75511192`
- `work/traced.svg` (`729` B): `1c10725dd067404202a3fb16bdb3467361b8265ccfddebd4762085455c3b246e`
- `work/test.sqlite3` (`16,384` B): `1f6aa0d041829ea774c218581ff31c09efcc7203d9c1ff57f1c40ebfbbd14f1f`
- `work/query.sql` (`55` B): `2505560ba9a66510318e05646cb48b4015006eaffcc1d0caf9ee6f482be1a2e8`
- `work/doc.md` (`86` B): `d45c8d72a1cf9c3e94c39d409b128977d677991d8814c3003bf0dd3ff09a76eb`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `55.47s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch36`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 25s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch36`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-876`: `PASS` (`2021` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-876`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/m12_batch36` removed inside WSL and verified absent (`No such file or directory`).
