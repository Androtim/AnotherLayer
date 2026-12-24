# Entry #776: M12 qpdf, esbuild, brotli, Luau, and Ninja Batch 15

**Date:** 2026-12-24
**Branch:** `entry776-m12-qpdf-esbuild-spirvtools-lua-batch15`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified official, unmodified Windows x64 open-source releases (stored strictly in `/tmp/al_test_776/` outside the repository) across diverse native toolchains (C++ MSVC DLL + EXE, Go runtime, C MSVC static, C++ MSVC VM/JIT/typechecker, and C++ MSVC build tool) under `al-run --exec <exe> --no-gpu` on Linux (WSL).

All 5 tool suites already resolved 100% of their static imports on Linux, so testing focused on real end-to-end workloads. That surfaced a genuine `MSVCP140.dll` runtime bug: `luau-analyze.exe` crashed with `EXCEPTION_ACCESS_VIOLATION` at `luau-analyze.exe+0x2b0c4` because `human_cpp_batch2::hle_ostream_ins_sb` (`basic_ostream<char>::operator<<(basic_streambuf<char>*)`) was a no-op. When Luau generated its built-in type definition preamble with `std::ostringstream`, streaming each sub-buffer via `<< sub_ss.rdbuf()` silently dropped every standard library declaration (`math`, `string`, `table`, `vector`, etc.), leaving 10 bare `}` lines that aborted parsing before `assert` was registered. Implementing `hle_ostream_ins_sb` per C++ `[ostream.inserters]/9` (with chunked copy, `underflow`/`uflow` fallback, self-aliasing safety, and `failbit`/`badbit` handling) fixed `luau-analyze.exe` completely on the first run.

Note on tool selection: `KhronosGroup/SPIRV-Tools` no longer ships standalone Windows zip releases on GitHub (official Windows binaries ship only inside the LunarG Vulkan SDK installer, and Chromium automated builds cover only Linux and macOS). `evanw/esbuild` `v0.28.2` ships its official unmodified Windows x64 Go binary in the `@esbuild/win32-x64` npm tarball. Alongside `qpdf`, `esbuild`, and `brotli`, we verified Roblox's official `luau-lang/luau` `0.751` suite (`luau.exe`, `luau-compile.exe`, `luau-analyze.exe`, `luau-ast.exe`) and `ninja-build/ninja` `v1.13.2` (`ninja.exe`).

### Live-Verified End-to-End (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `live_com_leaked=0`)

1. **`qpdf/qpdf` `v12.4.4` (Apache-2.0, C++ MSVC: `qpdf.exe` dynamically loading `qpdf30.dll`):**
   - Import coverage: `qpdf.exe` `60/67` static (`7` forwarded to `qpdf30.dll` via `dyn_load=1`); `qpdf30.dll` `311/311` (`hle=28`, `host=275`, `stub=8`, `unresolved=0`).
   - `--version`: printed `qpdf version 12.4.4` (`hle_calls=3,302`, `wall=244.58ms`).
   - `--check input.pdf`: passed (`No syntax or stream encoding errors found`, `hle_calls=13,100`, `wall=347.24ms`).
   - `--show-npages input.pdf`: printed `2` (`hle_calls=5,299`, `wall=283.07ms`).
   - `--linearize --object-streams=generate input.pdf linear.pdf`: wrote `1,801`-byte linearized PDF (`wall=283.96ms`); `--check linear.pdf` confirmed `PDF Version: 1.5`, `File is linearized` (`wall=251.74ms`).
   - `--encrypt userpw ownerpw 256 -- input.pdf enc.pdf`: wrote `1,751`-byte AES-256 PDF (`hle_calls=120,231`, `wall=774.68ms`).
   - `--password=userpw --show-encryption enc.pdf`: confirmed `R = 6`, `AESv3` stream/string/file encryption (`hle_calls=139,435`, `wall=4340.98ms`).
   - `--password=userpw --show-npages enc.pdf`: printed `2` (`hle_calls=139,423`, `wall=619.50ms`).
   - `--password=userpw --decrypt enc.pdf dec.pdf`: wrote `1,117`-byte decrypted PDF (`hle_calls=140,111`, `wall=675.48ms`); `--check dec.pdf` confirmed `File is not encrypted` (`wall=214.29ms`).
   - `--json input.pdf`: emitted valid JSON v2 dump of catalog, pages, streams, font, and trailer (`hle_calls=6,305`, `wall=237.16ms`).
   - `--split-pages input.pdf page_%d.pdf`: emitted `page_1.pdf` (`719` B) and `page_2.pdf` (`737` B), both passed `--check` (`wall=217.04ms` / `210.03ms`).
   - Out-of-scope follow-up noted: `qpdf --is-encrypted enc.pdf` and wrong-password checks throw MSVC C++ `QPDFExc` (`0xe06d7363`), which exits uncaught via `CxxThrowException(.?AVQPDFExc@@)` in `al-runtime`'s SEH dispatcher (outside `win64_os_ext/` scope).

2. **`evanw/esbuild` `v0.28.2` (MIT, Go Windows x64: `esbuild.exe`):**
   - Import coverage: `50/50` (`hle=10`, `host=40`, `stub=0`, `unresolved=0`).
   - `--version`: printed `0.28.2` (`hle_calls=287`, `dyn_load=6`, `dyn_proc=14`, `wall=277.74ms`).
   - Multi-module TypeScript bundle + minify + sourcemap (`entry.ts --bundle --minify --sourcemap --platform=node --outfile=bundle.js`, `cwd=work`): wrote `bundle.js` (`224` B) and `bundle.js.map` (`1,023` B) in `8ms` (`hle_calls=696`, `wall=233.45ms`). Confirmed dead export `unusedHelper` (`SHOULD_BE_TREE_SHAKEN`) was tree-shaken out.
   - Multi-module ESM bundle (`entry.ts --bundle --format=esm --target=es2022 --outfile=bundle.esm.js`, `cwd=work`): wrote clean `303`-byte ES module in `7ms` (`hle_calls=866`, `wall=337.73ms`).
   - Single-file TS minify (`single.ts --minify --outfile=single.js`): wrote `64`-byte minified JS (`hle_calls=1,483`, `wall=520.34ms`).
   - Path note: passing a POSIX absolute path like `/tmp/al_test_776/work/entry.ts` causes Go's Windows `filepath.Clean` to rewrite leading `/` to `\`, so relative imports fail unless run from the project directory (`cwd=work`).

3. **`google/brotli` `v1.2.1` (MIT, Google C MSVC static: `brotli.exe`):**
   - Import coverage: `67/67` (`hle=7`, `host=60`, `stub=0`, `unresolved=0`).
   - `--version`: printed `brotli 1.2.1` (`hle_calls=4`, `wall=138.35ms`).
   - `131,072`-byte payload at `-q 6`: compressed to `65` B (`wall=152.63ms`), `-t` passed (`wall=189.41ms`), `-d` decoded with exact SHA-256 match (`wall=140.74ms`).
   - `131,072`-byte payload at max quality `-q 11`: compressed to `63` B (`wall=198.47ms`), `-d` decoded with exact SHA-256 match (`wall=125.84ms`).
   - `1,048,576`-byte (1 MiB) payload at `-q 4`: compressed to `66` B (`wall=748.66ms`), `-d` decoded with exact SHA-256 match (`wall=121.91ms`).

4. **`luau-lang/luau` `0.751` (MIT, C++ MSVC VM + x64 JIT + compiler + typechecker):**
   - Import coverage: `luau.exe` `189/189` (`hle=7`, `host=182`, `unresolved=0`); `luau-compile.exe` `136/136`; `luau-analyze.exe` `236/236` (`hle=7`, `host=229`, `unresolved=0`).
   - `luau.exe bench.luau` (bytecode VM): printed `fib(30)=832040`, `dist=5.0000`, `primes<=10000=1229` (`hle_calls=498`, `wall=167.67ms`).
   - `luau.exe --codegen bench.luau` (native x86-64 JIT): printed identical results (`hle_calls=1,647`, `wall=177.62ms`).
   - `luau-compile.exe --text -O2 bench.luau`: emitted full Luau bytecode listing (`rc=0`); `--binary -O2 bench.luau`: emitted `1,745`-byte bytecode (`rc=0`).
   - `luau-ast.exe bench.luau`: emitted full JSON AST (`rc=0`).
   - `luau-analyze.exe` (after `hle_ostream_ins_sb` fix, previously crashed at `luau-analyze.exe+0x2b0c4`):
     - `--mode=strict min.luau`: `exit_code=0`, `hle_errors=0` (`hle_calls=53,925`, `wall=1822.75ms`).
     - `--mode=strict --solver=new bench.luau`: `exit_code=0`, `hle_errors=0` (`hle_calls=64,282`, `wall=1374.24ms`).
     - `--mode=strict --solver=old bench.luau`: `exit_code=0`, `hle_errors=0` (`hle_calls=54,251`, `wall=1412.18ms`).
     - `--mode=strict bad.luau`: caught exact type error `bad.luau(2,19): TypeError: Expected this to be 'number', but got 'string'` (`exit_code=1`, expected).
     - `--annotate bench.luau`: printed full inferred type annotations (`exit_code=0`, `hle_calls=64,427`).

5. **Bonus: `ninja-build/ninja` `v1.13.2` (Apache-2.0, C++ MSVC: `ninja.exe`):**
   - Import coverage: `136/136` (`hle=15`, `host=118`, `stub=3`, `unresolved=0`).
   - `--version`: printed `1.13.2` (`hle_calls=157`, `dyn_load=9`, `dyn_proc=18`, `wall=655.72ms`).
   - `-n -C . app` dry-run: scheduled `a.o`, `b.o`, and `app` cleanly (`hle_calls=517`, `wall=167.65ms`).
   - `-C . -t graph app`: emitted valid Graphviz DOT dependency graph (`hle_calls=280`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs`:**
   - Implemented `hle_ostream_ins_sb` (`MSVCP140.dll!??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z`) per C++ `[ostream.inserters]/9`: validates stream/buffer pointers and initial `ios_base` state, sets `badbit` on null source/destination buffers or short writes, streams in 4,096-byte scratch chunks (safe even if `dst_sb == sb` triggers reallocation), supports lazy `underflow()` refill and single-character `uflow()` fallback, bounds total transfer by `MAX_STD_STREAM_WRITE_BYTES`, and sets `failbit` when zero bytes are inserted.
2. **`crates/al-hle/src/win64_os_ext/human_cpp_batch15.rs` (new):**
   - Added `classify_export`/`lookup_export` stubs (no duplicate symbol registrations) and `6` unit tests (including `x86_64` `underflow`/`uflow` callback tests) covering export classification/lookup, null and non-good state contracts, multi-chunk (> 4 KiB) transfer, empty-source `failbit`, lazy `underflow`/`uflow` streaming, and self-aliased `dst_sb == sb` safety.
3. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `pub mod human_cpp_batch15;` and wired `classify_export`/`lookup_export`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloaded archives and test outputs stayed strictly in `/tmp/al_test_776/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `qpdf-12.4.4-msvc64.zip` | `18,505,209` B | `1923ff288877af3ed67dcf3cfa2ef17eebb7e7b230f6775beeb2aa85dbd6cdad` | `qpdf/qpdf` `v12.4.4` (Apache-2.0) |
| `esbuild-0.28.2.tgz` | `4,829,680` B | `7286c3611b6f1f4c4d9ec90adcbc478407ff0d28ead96567f361d53e67613e19` | `evanw/esbuild` `v0.28.2` (MIT) |
| `brotli-1.2.1-x64-windows-static.zip` | `370,564` B | `9556acc3223662402cbc5b1a3fa3c4328badf231a7ed1be7128fc6750207188e` | `google/brotli` `v1.2.1` (MIT) |
| `luau-0.751-windows.zip` | `3,282,967` B | `07381c4c45006cbf4e26082729163ad89a7dea41430430c5dbb1322ab99e1752` | `luau-lang/luau` `0.751` (MIT) |
| `ninja-win.zip` | `291,570` B | `07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65` | `ninja-build/ninja` `v1.13.2` (Apache-2.0) |

### Key Binaries and Verified Outputs

- `qpdf.exe`: `0e55f6c92032a4619b7018100142f930d8beaa37594527a09f9cc4875834e3de`
- `qpdf30.dll`: `9f23116d9369736490ae1aa8523935e1147ad80cff8b6e223fd86801af78b0ef`
- `esbuild.exe`: `c7bee37877d0aa6a046e52783fa0a2cf1a9ce5579d68bb3083bda99d4bff18ef`
- `brotli.exe`: `3a4dc67822e9bd5182b31180f762f014540408adeb8a149939649b5af1c0408c`
- `luau.exe`: `74500071f0c2f02e199fefc4b48472bb7e83b9fe7d9b7059dff68b2098559189`
- `luau-compile.exe`: `3cee501c9ce6f2f08253194de624521d42e14545a2dee9aac51eac05527a7da7`
- `luau-analyze.exe`: `16e1205eeee6a96305c98edddaa01bc25a32bef22649ba50f527b574a3cbcc9e`
- `luau-ast.exe`: `8563b44df69733ba1008a64009afccf2450a485fe725bcad920722a72ab11994`
- `ninja.exe`: `e52a7ad9538d9618c67a0bd777964e2eec8a30f68b810a2f6adce1f2daf847b8`
- `input.pdf` (`914` B): `b1cd8792df75a6b29b21bd0212e9fe23de33d7c59f118e64fd135b3cb6f921da`
- `linear.pdf` (`1,801` B): `c2ac0d680e2191931f338e3085234d5f0c4cebae4dd0db6fa0d5f568cf58f121`
- `enc.pdf` (`1,751` B): `219bb6dead389f13a124bfbb65479850319368a3178cd54ffd0d7f4c8fc207bf`
- `dec.pdf` (`1,117` B): `7a875aa4192cbfd09cd1052d6a77c9a107232c0a28744708580e1feae80c6b9d`
- `page_1.pdf` (`719` B): `e0c7604ca96afb45aab87eeed26e358079f6baf76ae18744493ca0a9b535e023`
- `page_2.pdf` (`737` B): `c7fe6b92854a2b41d6d3f0846c92c0fa23c92f916f76f952fb93f319b55f6467`
- `bundle.js` (`224` B): `93885a17acc7200417fa0781c7972c55a2680e30b518283b131b705bd731a054`
- `bundle.js.map` (`1,023` B): `8656120370c2f1ffbeac22457821ec811f081265b409bbfa9ca0096eb816ab72`
- `bundle.esm.js` (`303` B): `29d9985c3d3910dab1d731909dada5f2167f5b2b2af4cc40b6d5266c433d3fe1`
- `sample.bin` / `sample_out.bin` / `sample11_out.bin` (`131,072` B, exact match): `67e2975841bf88a4aff168e3eb28a5405a5f6e9ab9837f4c5b3fdaa0da88d21b`
- `sample.br` (`65` B): `54833a244cf22858a7fedf776ae15930692cc58f54ad854fce8b2e13e667622c`
- `sample11.br` (`63` B): `62d8a4501808dbd8af2df5768d8755984fc694ee87c5e283be0ebcb3a67e81f7`
- `big.bin` / `big_out.bin` (`1,048,576` B, exact match): `fc3be470a26245a5d2a5098df792e6a77dc7470b144f95485907be13d6fe146c`
- `big.br` (`66` B): `cf2bde28f1b1c09cd030db9b4310243b50486491b222c74a91e8d867b153ebed`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings, `1m 17s`; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch15`: passed (`6 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch15`: passed (`6 passed; 0 failed; 0 ignored; 0.08s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`13m 52s`, rebuilt prior to live `luau-analyze.exe` verification).
- `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-776`: passed (`1493` files scanned).
- `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-776`: passed (`48` progress/trace files validated).
