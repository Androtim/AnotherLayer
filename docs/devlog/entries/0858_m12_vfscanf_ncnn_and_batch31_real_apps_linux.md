# Entry #858: Fix `hle_stdio_common_vfscanf` for Real `ncnn` Graph Parsing and Live-Verify M12 Batch 31 Real Win64 Apps on Linux

**Date:** 2027-01-01
**Branch:** `entry858-m12-vfscanf-ncnn-matinfo-batch31-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry closes the real UCRT scanning bug discovered in Entry #853 (Batch 30), adds two missing documented Win64 exports in `human_cpp_batch31`, and live-verifies **15 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / Zlib)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/home/androtim/al-cache/tmp-batch31/`, never committed) across C++, Zig, Rust, and Go under `al-run --exec <exe> --no-gpu` on Linux (WSL).

1. **Real HLE fix (`crates/al-hle/src/win64_os_ext/gui_apps_batch8.rs`):** Replaced the `hle_stdio_common_vfscanf` stub (which previously returned `0`) with a bounds-checked, streaming pure-Rust implementation reading directly from guest `FILE*` streams via active CRT hooks (with fallback to `crt_gdi` standalone streams) and rewinding pushed-back lookahead bytes via `SEEK_CUR`. Both `Tencent/ncnn` `ncnnoptimize.exe` and `ncnn2mem.exe` now parse real `7767517` multi-layer `.param` graphs (including floats, strings, array params, and weights), fuse layers, run shape inference, and emit valid optimized graphs and C++ headers.
2. **New Win64 exports (`crates/al-hle/src/win64_os_ext/human_cpp_batch31.rs`):** Added `shlwapi.dll!SHGetValueA` and `msvcp140.dll!?_Init_dtor@Init@ios_base@std@@CAXPEAV123@@Z` (zero duplicates with prior batches), wired into `crates/al-hle/src/win64_os_ext/mod.rs`.
3. **M12 Batch 31 live verification (15 fresh permissive apps, zero overlap with Batches 1-30):**
   - `WebAssembly/binaryen` `version_134.a` (Apache-2.0, C++ Wasm compiler/optimizer, 14 tools)
   - `odin-lang/Odin` `dev-2026-12a` (Zlib, C++/LLVM Odin compiler with `71.9 MB` `LLVM-C.dll`)
   - `tigerbeetle/tigerbeetle` `0.18.2` (Apache-2.0, Zig financial accounting database)
   - `mozilla/sccache` `v0.23.0` (Apache-2.0, Rust shared compiler cache)
   - `gleam-lang/gleam` `v1.20.0` (Apache-2.0, Rust Gleam compiler and formatter)
   - `sharkdp/pastel` `v0.12.0` (MIT/Apache-2.0, Rust color manipulation CLI)
   - `bytecodealliance/wizer` `v11.0.3` (Apache-2.0 WITH LLVM-exception, Rust Wasm pre-initializer)
   - `ajeetdsouza/zoxide` `v0.11.0` (MIT, Rust smart `cd` CLI)
   - `FiloSottile/mkcert` `v1.4.4` (BSD-3-Clause, Go local TLS certificate tool)
   - `rhysd/actionlint` `v1.7.12` (MIT, Go GitHub Actions workflow linter)
   - `mvdan/sh` `v3.15.0` (BSD-3-Clause, Go `shfmt` shell formatter)
   - `zricethezav/gitleaks` `v8.30.1` (MIT, Go secret scanner)
   - `bazelbuild/buildtools` `v10.3.0` (Apache-2.0, Go `buildifier` Bazel formatter)
   - `nektos/act` `v0.2.99` (MIT, Go local GitHub Actions runner)
   - `prometheus/prometheus` `v3.17.0` (Apache-2.0, Go monitoring TSDB and `promtool`)

## HLE Fix: Streaming `__stdio_common_vfscanf`

In Entry #853, `ncnnoptimize.exe` and `ncnn2mem.exe` opened real `.param` files cleanly but printed `parse magic failed` / `read magic failed 0` because `hle_stdio_common_vfscanf` in `crates/al-hle/src/win64_os_ext/gui_apps_batch8.rs` returned `0`.

The new implementation introduces `FileScanReader` and `vfscanf_core` in `gui_apps_batch8.rs`:
- **Stream integration:** reads byte-by-byte from `crt_gdi_ext::active_hooks()` (`stream_read_byte`), falling back to `default_os_ext().crt_gdi.read_local_stream` for standalone unit-test streams. Pushed-back lookahead bytes are rewound cleanly on exit via `crt_gdi_ext::hle_crt_fseek(stream, -back, SEEK_CUR)` (safely no-oping on non-seekable streams such as `stdin`).
- **Format coverage:** supports `%d`, `%i` (decimal, `0x` hex, leading-`0` octal), `%u`, `%o`, `%x`, `%X`, `%p`, `%f`/`%F`/`%e`/`%E`/`%g`/`%G` (including scientific notation, `inf`, `infinity`, `nan`, and `%lf`/`%lg`/`%le` doubles), `%s`, `%c`, `%[...]` scansets (reusing `godot_batch4::match_scanset`), `%n`, width limits, `%*` assignment suppression, `hh`/`h`/`l`/`ll`/`L`/`z`/`t`/`j`/`I`/`I32`/`I64` length modifiers (respecting Win64 LLP64 32-bit `long`), whitespace skipping, literal matching (`%%`, `=`, `,`), EOF handling (`-1` when no conversion attempted), and `_CRT_INTERNAL_SCANF_SECURECRT` (`options & 1`) buffer-size checks for `%s`, `%c`, and `%[...]`.
- **Bounds and pointer safety:** validates guest pointers before reading or writing, caps format scanning at `8,192` bytes, token buffers at `65,536` bytes, and float tokens at `512` bytes, and reuses `godot_batch4::scan_integer_token`.

### Re-verified Real `Tencent/ncnn` `20261020` Results (Before vs. After)

Tested directly against the Batch 30 `ncnn-20261020-windows-vs2022/x64/bin` binaries on Linux (`--no-gpu`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, `hle_errors=0`):

1. **`ncnnoptimize.exe` on `t2.param` + `tiny.bin` (2-layer Input -> ReLU):**
   - **Before (Batch 30):** printed `parse magic failed` and emitted empty graph `7767517\n0 0`.
   - **After (Entry #858):** printed `shape_inference`, `input = data`, `extract = relu1`, `estimated memory footprint = 0.07 KB = 0.00 MB` (`exit_code=0`, `hle_calls=1,166`, `wall=347.89ms`), emitting:
     - `7767517`
     - `2 2`
     - `Input data 0 1 data -23330=5,3,4,4,1,1 0=4 1=4 2=1`
     - `ReLU relu1 1 1 data relu1 -23330=5,3,4,4,1,1`
2. **`ncnnoptimize.exe` on 4-layer `model.param` + `model.bin` (Input -> Conv 3x3 with 108 fp32 weights + 4 biases -> LeakyReLU `0.1` -> Pooling 2x2):**
   - Printed `fuse_convolution_activation conv1 relu1`, `shape_inference`, `input = data`, `extract = pool1`, `estimated memory footprint = 2.93 KB = 0.00 MB`, `mac = 6912 = 0.01 M` (`exit_code=0`, `hle_calls=1,391`, `wall=339.88ms`).
   - Emitted `model_opt.param` (`326` B, 3 fused layers with `-23310=1,1.000000e-1` float parameter preserved) and `model_opt.bin` (`452` B).
3. **`ncnn2mem.exe` on `model.param` + `model.bin`:**
   - **Before (Batch 30):** printed `read magic failed 0`.
   - **After (Entry #858):** exited `0` (`hle_calls=1,764`, `wall=464.26ms`), emitting valid `model.id.h` (`383` B with `LAYER_data=0`, `LAYER_conv1=1`, `LAYER_relu1=2`, `LAYER_pool1=3`), `model.param.bin` (`240` B, little-endian magic `0x007685dd` = `7767517` and `0x3dcccccd` = `0.1f`), and `model.mem.h` (`3,878` B).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch31.rs`)

Implemented **2 missing documented Win64 exports** (zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and the `"shell32.dll" | "shlwapi.dll"` and `"msvcp140.dll"` arms of `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`shlwapi.dll` (1 export):** `SHGetValueA(hkey, pszSubKey, pszValue, pdwType, pvData, pcbData)` delegates directly to `advapi32::Advapi32State::reg_get_value_ex` with `RRF_RT_ANY`, avoiding temporary handle allocation while enforcing `pvData == NULL` size queries and `ERROR_MORE_DATA`.
- **`msvcp140.dll` (1 export):** `?_Init_dtor@Init@ios_base@std@@CAXPEAV123@@Z` companion teardown helper to Batch 28 `?_Init_ctor@Init@ios_base@std@@CAXPEAV123@@Z`, leaving standard streams live for process lifetime to prevent teardown order faults.

## Live-Verified Batch 31 Apps and Functional Outputs

All runs used `/home/androtim/al-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `WebAssembly/binaryen` `version_134.a` (Apache-2.0, C++ Wasm compiler/optimizer, 14/14 tools exit `0`)
All 14 CLI tools passed `--version` with `exit_code=0`, `unresolved=0`, and `hle_errors=0`: `wasm-as.exe`, `wasm-opt.exe`, `wasm-dis.exe`, `wasm-shell.exe`, `wasm2js.exe`, `wasm-ctor-eval.exe`, `wasm-embed.exe`, `wasm-emscripten-finalize.exe`, `wasm-fuzz-lattices.exe`, `wasm-fuzz-types.exe`, `wasm-merge.exe`, `wasm-metadce.exe`, `wasm-reduce.exe`, `wasm-split.exe`.
- **Full functional pipeline:**
  - `wasm-as.exe add.wat -o add.wasm`: assembled `44`-byte WebAssembly module (`exit_code=0`, `100` imports, `hle_calls=4,288`, `wall=220.86ms`).
  - `wasm-opt.exe -O3 add.wasm -o add_opt.wasm`: folded `i32.add(a, 0)` to the canonical `41`-byte module (`f61fd62f...`, identical to `wasm-tools` output in Batch 30; `exit_code=0`, `hle_calls=10,673`, `wall=250.65ms`).
  - `wasm-dis.exe add_opt.wasm -o add_opt.wat`: disassembled to `202` B valid WAT (`exit_code=0`, `hle_calls=4,039`, `wall=219.55ms`).
  - `wasm2js.exe add_opt.wasm -o add_opt.js`: lowered to `524` B asm.js (`exit_code=0`, `hle_calls=13,016`, `wall=268.94ms`).
  - `wasm-shell.exe sample.wast`: evaluated `mul(6, 7) == 42` and printed `all checks passed.` (`exit_code=0`, `hle_calls=4,328`, `wall=222.75ms`).

### 2. `odin-lang/Odin` `dev-2026-12a` (Zlib, C++/LLVM compiler + `71.9 MB` `LLVM-C.dll`)
- `LLVM-C.dll --inspect-only`: `174/174` imports resolved (`unresolved=0`).
- `odin.exe version`: printed `version dev-2026-12a` (`exit_code=0`, `relocs=6,402`).
- `odin.exe check hello.odin -file`: loaded `LLVM-C.dll` side-by-side (`dyn_load=10`, `dyn_proc=13`, OS imports `137/137` resolved, `454` static `LLVM-C.dll` imports bound at runtime) and typechecked cleanly (`exit_code=0`, `hle_calls=1,836,587`, `wall=2,778.58ms`).
- `odin.exe build hello.odin -file -build-mode:obj -target:windows_amd64 -out:hello_win.obj`: compiled `hello.odin` and the Odin `core`/`base` runtime into **56 real AMD64 COFF `.obj` files** (including `hello-main.obj`, `828` B) on Linux (`exit_code=0`, `hle_calls=1,986,432`, `hle_errors=0`). Linking to `.exe` without `-build-mode:obj` exited `1` reporting the expected absence of Windows SDK / MSVC `link.exe`.

### 3. `tigerbeetle/tigerbeetle` `0.18.2` (Apache-2.0, Zig financial database)
- `tigerbeetle.exe version`: printed `TigerBeetle version 0.18.2+45b27ba` (`exit_code=0`, `103` imports, `unresolved=0`, `796` relocs).

### 4. `mozilla/sccache` `v0.23.0` (Apache-2.0, Rust shared compiler cache)
- `sccache.exe --version`: printed `sccache 0.23.0` (`exit_code=0`, `218` imports, `unresolved=0`, `29,538` relocs).
- `sccache.exe --help`: printed full CLI usage (`exit_code=0`, `hle_calls=2,100`, `wall=476.92ms`).

### 5. `gleam-lang/gleam` `v1.20.0` (Apache-2.0, Rust compiler and formatter)
- `gleam.exe --version`: printed `gleam 1.20.0` (`exit_code=0`, `252` imports, `unresolved=0`, `35,588` relocs).
- `gleam.exe format --check hello.gleam` reported unformatted input (`exit_code=1` by design, `hle_calls=2,012`, `wall=413.08ms`); `gleam.exe format hello.gleam` exited `0` (`hle_calls=1,971`, `wall=454.25ms`) and rewrote `hello.gleam` to canonical `pub fn add(a: Int, b: Int) -> Int {\n  a + b\n}\n`.

### 6. `sharkdp/pastel` `v0.12.0` (MIT/Apache-2.0, Rust color CLI)
- `pastel.exe --version`: printed `pastel 0.12.0` (`exit_code=0`, `120` imports, `unresolved=0`).
- `pastel.exe format hex cornflowerblue`: printed `#6495ed` (`exit_code=0`, `hle_calls=1,339`, `wall=70.86ms`).
- `pastel.exe gradient -n 4 red blue`: printed exact 4-step HSL gradient (`exit_code=0`, `hle_calls=1,884`, `wall=68.07ms`).

### 7. `bytecodealliance/wizer` `v11.0.3` (Apache-2.0 WITH LLVM-exception, Rust Wasm pre-initializer)
- `wizer.exe --help`: printed full usage (`exit_code=0`, `152` imports, `unresolved=0`, `24,774` relocs, `hle_calls=4,187`, `wall=372.96ms`). Note: `wizer` `v11.0.3` does not accept `--version` or `-V` (returns clap exit `2`).

### 8. `ajeetdsouza/zoxide` `v0.11.0` (MIT, Rust smart `cd` CLI)
- `zoxide.exe --version`: printed `zoxide 0.11.0` (`exit_code=0`, `123` imports, `unresolved=0`).
- `zoxide.exe init bash`: emitted shell integration script (`exit_code=0`, `hle_calls=831`, `wall=66.81ms`).

### 9. `FiloSottile/mkcert` `v1.4.4` (BSD-3-Clause, Go)
- `mkcert.exe --version`: printed `v1.4.4` (`exit_code=0`, `39` imports, `unresolved=0`, `10,594` relocs).
- `mkcert.exe -help`: printed full usage (`exit_code=0`, `hle_calls=447`, `wall=50.22ms`).

### 10. `rhysd/actionlint` `v1.7.12` (MIT, Go)
- `actionlint.exe -version`: printed `1.7.12` (`exit_code=0`, `47` imports, `unresolved=0`, `24,596` relocs).
- `actionlint.exe -color=false ci.yml`: linted GitHub Actions workflow cleanly (`exit_code=0`, `hle_calls=503`, `wall=100.17ms`).

### 11. `mvdan/sh` `v3.15.0` (BSD-3-Clause, Go)
- `shfmt.exe --version`: printed `v3.15.0` (`exit_code=0`, `47` imports, `unresolved=0`, `18,034` relocs).
- `shfmt.exe -i 2 dirty.sh`: formatted to `if [ "$a" = "1" ]; then echo hi; fi` (`exit_code=0`, `hle_calls=288`, `wall=88.02ms`).

### 12. `zricethezav/gitleaks` `v8.30.1` (MIT, Go)
- `gitleaks.exe version`: printed `8.30.1` (`exit_code=0`, `48` imports, `unresolved=0`, `81,370` relocs).
- `gitleaks.exe detect --no-git --source clean.txt`: scanned fixture cleanly (`exit_code=0`, `hle_calls=2,370`, `wall=711.08ms`).

### 13. `bazelbuild/buildtools` `v10.3.0` (Apache-2.0, Go)
- `buildifier.exe --version`: printed `buildifier version: 10.3.0` (`exit_code=0`, `47` imports, `unresolved=0`, `32,524` relocs).
- `buildifier.exe -mode=print_if_changed BUILD.bazel`: sorted `srcs` and formatted BUILD file (`exit_code=0`, `hle_calls=444`, `wall=110.70ms`).

### 14. `nektos/act` `v0.2.99` (MIT, Go)
- `act.exe --version`: printed `act version 0.2.99` (`exit_code=0`, `48` imports, `unresolved=0`, `105,140` relocs).
- `act.exe --help`: printed full usage (`exit_code=0`, `hle_calls=759`, `wall=271.00ms`).

### 15. `prometheus/prometheus` `v3.17.0` (Apache-2.0, Go)
- `prometheus.exe --version`: printed `prometheus, version 3.17.0` (`exit_code=0`, `525,032` relocs).
- `promtool.exe --version`: printed `promtool, version 3.17.0` (`exit_code=0`, `438,732` relocs).
- `promtool.exe check rules rules.yml`: printed `Checking rules.yml` / `SUCCESS: 1 rules found` (`exit_code=0`, `hle_calls=2,587`, `wall=1,020.45ms`).

## Follow-Up Notes

1. **`filament/bin/matinfo.exe` null-pointer dereference on `simple.filamat` (from Batch 30):** Re-confirmed unchanged (`EXCEPTION_ACCESS_VIOLATION` `0xc0000005` reading `0x0` at `matinfo.exe+0x370761`, `unwind_info=0x004cfe50`, `hle_calls=995`, `hle_errors=0`). Needs a focused guest disassembly/runtime trace in a future entry.
2. **`libjxl/libjxl` `v0.13.0` (`jxl-x64-windows-static.zip`, `40,648,942` B, SHA-256 `e394519c05ea9e5b83947f89b40afbf1ea7c631a608406c5de945a4c5bdcdcb7`, BSD-3-Clause):** Downloaded successfully, but entries use ZIP compression method 9 (Deflate64), which is unsupported by Python `zipfile` and Windows `tar.exe` on this host (7-Zip not installed). Excluded from the 15 live-verified passes above.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test artifacts stayed strictly outside the repository under `/home/androtim/al-cache/tmp-batch31/` (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `binaryen_binaryen-version_134.a-x86_64-windows.tar.gz` | 119,809,285 | `ef0abc38c2ff255e767709ee8796597bfb728f3eb5715eed9041b6398ac7ed16` | Apache-2.0 |
| `odin_odin-windows-amd64-dev-2026-12a-christmas.zip` | 163,525,853 | `d5553b2200d810cdaf8b0a5bb9926a9b69d5626e7d857640327395a8045400d3` | Zlib |
| `tigerbeetle_tigerbeetle-x86_64-windows.zip` | 7,463,093 | `1f99eb0ef155387868f87a4249cc02382768218a17b96d832909b75c412239a8` | Apache-2.0 |
| `sccache_sccache-v0.23.0-x86_64-pc-windows-msvc.zip` | 11,049,383 | `7c206a459043cedd80071427ab405001db4dc839fef9eb39989f24246d3d201e` | Apache-2.0 |
| `gleam_gleam-v1.20.0-x86_64-pc-windows-msvc.zip` | 8,923,249 | `667b72d3ce1b326c04f503709dcbc840e7e3881c0b539c66a11a16886d6698eb` | Apache-2.0 |
| `pastel_pastel-v0.12.0-x86_64-pc-windows-msvc.zip` | 519,163 | `51e914b0308b089f032c481e786d67a9f11d8857f4ffe99405f3452e77582393` | MIT/Apache-2.0 |
| `wizer_wizer-v11.0.3-x86_64-windows.zip` | 6,108,357 | `5ddb3d3f3f3471b522b49cf88d106e94f33021b5d1d67343cae535246c455f8b` | Apache-2.0 WITH LLVM-exception |
| `zoxide_zoxide-0.11.0-x86_64-pc-windows-msvc.zip` | 578,744 | `cfc6e70f4daa794502023f90eb810756e678e90c7c98d8b95e55c26daa25c6e8` | MIT |
| `mkcert_mkcert-v1.4.4-windows-amd64.exe` | 4,896,256 | `d2660b50a9ed59eada480750561c96abc2ed4c9a38c6a24d93e30e0977631398` | BSD-3-Clause |
| `actionlint_actionlint_1.7.12_windows_amd64.zip` | 2,479,065 | `6e7241b51e6817ea6a047693d8e6fed13b31819c9a0dd6c5a726e1592d22f6e9` | MIT |
| `shfmt_shfmt_v3.15.0_windows_amd64.exe` | 3,917,824 | `78a8d36b2e43fb791f47e34a8185f0252da0111dba89f86bc66482d0815859a5` | BSD-3-Clause |
| `gitleaks_gitleaks_8.30.1_windows_x64.zip` | 8,438,883 | `d29144deff3a68aa93ced33dddf84b7fdc26070add4aa0f4513094c8332afc4e` | MIT |
| `buildifier_buildifier-windows-amd64.exe` | 10,475,008 | `65e88c94e1c332d7db7853f8c6e017af70970d732eaa0df5062af4e2992fbab3` | Apache-2.0 |
| `act_act_Windows_x86_64.zip` | 8,704,367 | `f65de87205f8a45bf73d8fc63819cab65f60195f1e815a4c472e944af723d6a6` | MIT |
| `prometheus_prometheus-3.17.0.windows-amd64.zip` | 119,792,064 | `855e5b8faef5b332da9ee49dd18cb14eaa8e215cdccf0a7e54c3f24cec39f3d9` | Apache-2.0 |

### Key Extracted Binaries and Verified Functional Outputs

- `binaryen/wasm-as.exe` (`9,707,008` B): `37172ed7cd8d689dc9fcb063c48bd8fc92265f6c630a6cdd644044536167d3da`
- `binaryen/wasm-opt.exe` (`10,661,888` B): `72a4c8c2afd96d82118b95d631bad14e9f78e47f44aac728b0e65f0db8739561`
- `binaryen/wasm-dis.exe` (`9,693,696` B): `32daf3e7ae9d67c73a86304bdb8ac64a5f38f8b157c7e9d219ef5e73fe7cf979`
- `binaryen/wasm-shell.exe` (`10,017,792` B): `2c8904dd76caa1200587e548f135c4604612e38598e3ad40537b5997a4f2dffe`
- `binaryen/wasm2js.exe` (`10,042,368` B): `c645c1083f70dbb0b6c47948296654b83326b4d9497c7f92cb1faa658c36b798`
- `odin/odin.exe` (`4,601,856` B): `213774e71c6e0ea0742742290934acb8840758e3e236c6233a825587fe8a0f37`
- `odin/LLVM-C.dll` (`71,938,048` B): `33d7f6e569dbcf119d3789a5662b6ba43a6f88f4f0c6df3a95ea27c668118356`
- `tigerbeetle/tigerbeetle.exe` (`21,857,792` B): `5f6f3d17fb47e20a337afe8cca3c6dae440a975af929187d6fca729beb22d575`
- `sccache/sccache.exe` (`27,032,576` B): `efc8bad318b14a0febcc7f37ee7f3885bf12a38e3f79cf73ea1f8469c1da7199`
- `gleam/gleam.exe` (`24,370,008` B): `8cc9e0c99d00bf9967e440aa8e440ba658e4cca2c9903f3973b247f783d59faf`
- `pastel/pastel.exe` (`1,235,968` B): `9a9274773fa5de94b74cf8209b73d254aba16bbc4db4ba2f176cc324fa67145`
- `wizer/wizer.exe` (`18,883,584` B): `81ebf30a63f181d99a7b010dc1244b2a681fcdc394433c501128f1b05633a594`
- `zoxide/zoxide.exe` (`1,395,712` B): `a82860f903d957cb2e390cc038ae4c31c217ab6d836c759b1e6c4d4dca876f14`
- `mkcert/mkcert.exe` (`4,896,256` B): `d2660b50a9ed59eada480750561c96abc2ed4c9a38c6a24d93e30e0977631398`
- `actionlint/actionlint.exe` (`6,432,768` B): `54ca21be3de4c7cfa26914aa8b61bd76bf573ef3caac5f80d110558cdf241718`
- `shfmt/shfmt.exe` (`3,917,824` B): `78a8d36b2e43fb791f47e34a8185f0252da0111dba89f86bc66482d0815859a5`
- `gitleaks/gitleaks.exe` (`22,575,104` B): `17157e2ee8b76fc8b1d8bee607a250e34b8a8023c8bc81822d4b5ee4d78fcb7c`
- `buildifier/buildifier.exe` (`10,475,008` B): `65e88c94e1c332d7db7853f8c6e017af70970d732eaa0df5062af4e2992fbab3`
- `act/act.exe` (`22,604,800` B): `e1d839e9636fd18020a9bd387d5627f0eeb9ad6e32cf4942781e3d2e8dc84d89`
- `prometheus/prometheus.exe` (`153,790,976` B): `c5143c25cbbaca1014c5aa677d097526a851065f992b423032e7793820752f4f`
- `prometheus/promtool.exe` (`127,603,712` B): `b3e4915b511c1d57eeb7faad953e4959c1ae7a67bcc1e75c252f831bfc3007ff`
- `ncnn_verify/t2_opt.param` (`186` B): `870310725c256ca2d2c92fc9c6110bb201c4d778b5ff196eef3f645886b2e556`
- `ncnn_verify/model_opt.param` (`326` B): `cbd7352d24f978c0c7dd8ff59f6bb488e18c97715c102c4a7c413926e571bf5c`
- `ncnn_verify/model_opt.bin` (`452` B): `9548a9d1d7172e56ea6ca1e92d2b3f9df4e7ba7e48a767f3a05b114fa6538053`
- `ncnn_verify/model.id.h` (`383` B): `14fc5a3f682e2c288a3e25edddbd1daed5505f74fde51115b7f7b0d9293388f0`
- `ncnn_verify/model.param.bin` (`240` B): `b02a32540d388532f88e45b71e432641826cbf20d707fdf76b1704b5716acfed`
- `ncnn_verify/model.mem.h` (`3,878` B): `6e1827f1e87b3cbb1b34c7bf4c40299b3f0416964b04384a9f647482c2dc3873`
- `func/add.wasm` (`44` B): `3c17ae9cc8f8540cbfad9edc708edec9a2f9b7a295dc3b95181dba2b76bac30f`
- `func/add_opt.wasm` (`41` B): `f61fd62f57c41269c3c23f360eeaf1090b1db9c38651106674d48bc65dba88ba`
- `func/add_opt.wat` (`202` B): `a678c32021505534ce78167375efecaf25115ff494af75f50851ee2b5b02f4d7`
- `func/add_opt.js` (`524` B): `526aaa122e73c5ffafb93e19905bea726c1e2359ef2871947c6501a7b3e9b67f`
- `func/hello.gleam` (`46` B): `c4b62d313f07474691190e970c887da68c4e3537dbb3e6566a3b59b791b4ef7b`
- `func/hello-main.obj` (`828` B): `e7a16d7abc9718509e5ede339f49dbeaf7f56e86a28df09cca3d6958c02e2b6c`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 3 -- -D warnings`: passed (`0` warnings; `51.78s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch31`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle --lib -j 3 -- gui_apps_batch8`: passed (`4 passed; 0 failed; 0 ignored; 0.08s`).
- WSL (`/home/androtim/al-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs after wrapping the `param_body` byte literal in `gui_apps_batch8.rs`).
  - `cargo clippy -p al-hle --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `54.18s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch31`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle --lib -j 3 -- gui_apps_batch8`: passed (`4 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-858`: passed.
  - `xtask devlog-check --root C:\AnotherLayer-wt-858`: passed.
