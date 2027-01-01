# Entry #861: M12 Batch 32 Real Win64 3D UV Atlas, ML Runtime, C++ Math, Rust, and Go Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry861-m12-batch32-real-win64-gui-3d-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **28 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch32.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`), unlocking 100% Linux HLE import coverage for four major C/C++/Go binaries (`xo/usql`, `microsoft/onnxruntime`, `microsoft/mimalloc` `minject.exe`, and `facebook/watchman`), and live-verifies **15 strictly permissive (MIT / Apache-2.0 / BSD-2-Clause)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-31, kept strictly outside the repository under `/home/androtim/al-cache/tmp-batch32/`, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. `microsoft/UVAtlas` `oct2025` (MIT, C++ 3D UV atlas tool `uvatlastool.exe`): real isochart UV atlas computation and `.obj` export
2. `microsoft/onnxruntime` `v1.32.0` (MIT, C++ ML inference runtime `onnxruntime.dll`): **unlocked `467/477` -> `477/477`**, `exit_code=0 (EntryReturn)`
3. `aristocratos/btop4win` `v1.0.5` (Apache-2.0, C++ system monitor `btop4win.exe`)
4. `kimwalisch/primesieve` `v13.0` (BSD-2-Clause, C++ prime sieve `primesieve.exe`): exact count and nth-prime computation
5. `kimwalisch/primecount` `v9.1` (BSD-2-Clause, C++ prime counting `primecount.exe`): exact `pi(10^7) = 664579`
6. `microsoft/mimalloc` `v3.7.3` (MIT, C allocator utility `minject.exe`): **unlocked `68/69` -> `69/69`**, real PE64 import listing
7. `tree-sitter/tree-sitter` `v0.27.3` (MIT, Rust/C parser generator `tree-sitter.exe`)
8. `qdrant/qdrant` `v1.21.0` (Apache-2.0, Rust vector database `qdrant.exe`, `92.2 MB`)
9. `jj-vcs/jj` `v0.48.0` (Apache-2.0, Rust Jujutsu VCS `jj.exe`): real `git init` and `status` round-trip
10. `Wilfred/difftastic` `0.72.0` (MIT, Rust structural diff `difft.exe`, `88.2 MB`): real Rust AST diff
11. `oxc-project/oxc` `oxlint_v1.100.0` (MIT, Rust JS/TS linter `oxlint.exe`): real file lint across 96 rules
12. `sharkdp/numbat` `v1.24.0` (Apache-2.0, Rust unit-aware language `numbat.exe`): real unit conversion and arithmetic
13. `dprint/dprint` `0.67.2` (MIT, Rust pluggable code formatter `dprint.exe`)
14. `benbjohnson/litestream` `v0.5.22` (Apache-2.0, Go SQLite replication `litestream.exe`, `59.0 MB`)
15. `a-h/templ` `v0.3.1118` (MIT, Go HTML template compiler `templ.exe`): real `.templ` to `.go` code generation

Two additional binaries also reached **100% import coverage** after Batch 32 HLE wiring (`xo/usql` `354/356` -> `356/356` and `facebook/watchman` `760/776` -> `776/776`) and surfaced concrete runtime/loader follow-up items documented below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch32.rs`)

Implemented **28 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` (including a new `"msvcp140_1.dll"` arm) in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`kernel32.dll` / `kernelbase.dll` (2 exports, unlocks `xo/usql` `v0.22.2` `354/356` -> `356/356`):**
  - `CreateFileMappingFromApp`: reports `ERROR_NOT_SUPPORTED` (returns `NULL`) so callers such as Go/SQLite fall back cleanly to `ReadFile`/`WriteFile`.
  - `MapViewOfFileFromApp`: splits the 64-bit `FileOffset` into high/low DWORDs and delegates to `cli_batch6_ext::hle_map_view_of_file_ex`.
- **`ucrtbase.dll` / `msvcrt.dll` (4 exports, unlocks `mimalloc/minject.exe` `68/69` -> `69/69` and unblocks `watchman.exe` CRT imports):**
  - `strncat_s`: bounds-checked C11 Annex K / UCRT append honoring `_TRUNCATE` (`usize::MAX`) with `STRUNCATE` (`80`), `ERANGE` (`34`), and `EINVAL` (`22`). Unit testing caught and fixed an edge case where `_TRUNCATE` returned `0` instead of `STRUNCATE` when source bytes remained past available space.
  - `tmpfile_s`: validates output pointer (`EINVAL`), writes `NULL`, and returns `EACCES` without escaping to the host filesystem.
  - `_ctime64_s`: pure-Rust UTC formatting (`"Www Mmm dd hh:mm:ss yyyy\n\0"`) using the proleptic Gregorian civil-from-days conversion.
  - `asctime_s`: pure-Rust formatting of guest `struct tm` fields with full range validation.
- **`advapi32.dll` (4 exports, unblocks `watchman.exe`):** `ImpersonateLoggedOnUser` (reports `ERROR_PRIVILEGE_NOT_HELD` / `ERROR_INVALID_HANDLE`), `SaferCreateLevel`, `SaferCloseLevel`, and `SaferComputeTokenFromLevel`.
- **`dbghelp.dll` (2 exports, unblocks `watchman.exe`):** `SymInitializeW` and `SymGetLineFromAddrW64` (reports `ERROR_MOD_NOT_FOUND`).
- **`vcruntime140.dll` (1 export, unblocks `watchman.exe`):** `__AdjustPointer` implementing MSVC `PMD { mdisp, pdisp, vdisp }` virtual-base pointer adjustment.
- **`msvcp140_1.dll` (1 export, unlocks both `onnxruntime.dll` and `watchman.exe`):** `_Aligned_get_default_resource` returning a static `std::pmr::memory_resource` singleton backed by Rust `std::alloc`.
- **`msvcp140.dll` (14 exports, unlocks `onnxruntime.dll` `467/477` -> `477/477` and `watchman.exe` `760/776` -> `776/776`):**
  - `??0Init@ios_base@std@@QEAA@XZ` (companion ctor to Batch 28 `??1Init@ios_base@std@@QEAA@XZ`)
  - `?__ExceptionPtrCompare@@YA_NPEBX0@Z`
  - `?_XLgamma@std@@YANN@Z` (pure-Rust Lanczos IEEE 754 `f64` approximation)
  - `?getline@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z`
  - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z`
  - `??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@_J@Z`
  - `??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@K@Z`
  - `?_Addfac@_Locimp@locale@std@@AEAAXPEAVfacet@23@_K@Z` (delegates to `human_cpp_batch12::hle_locimp_addfac`)
  - `?widen@?$ctype@_W@std@@QEBA_WD@Z`
  - `?wclog@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A`
  - `?id@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@2V0locale@2@A`
  - `?_Getcat@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z`
  - `?put@?$time_put@_WV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@_WU?$char_traits@_W@std@@@2@V32@AEAVios_base@2@_WPEBUtm@@PEB_W4@Z`
  - `?put@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@DU?$char_traits@D@std@@@2@V32@AEAVios_base@2@DPEBUtm@@DD@Z`

## Live-Verified Batch 32 Apps and Functional Outputs

All runs used `/home/androtim/al-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `microsoft/UVAtlas` `oct2025` (MIT, C++ 3D UV atlas tool)
- `uvatlastool.exe --help`: printed full usage (`Microsoft (R) UVAtlas Command-line Tool Version 2025.11.2.1`, `exit_code=0`, `214/214` imports, `unresolved=0`, `hle_calls=88`, `wall=50.53ms`).
- **Functional isochart UV atlas:** `uvatlastool.exe -ft obj -y -o uvout/tri_uv.obj tri.obj` read `tri.obj` (4 vertices, 2 faces), computed `Output # of charts: 1, resulting stretching 0.000000, 4 verts`, and wrote `uvout/tri_uv.obj` (`256` B, `exit_code=0`, `hle_calls=6,025`, `wall=71.13ms`).

### 2. `microsoft/onnxruntime` `v1.32.0` (MIT, C++ ML inference runtime DLL)
- **Unlocked by Batch 32:** import coverage moved from `467/477` (`10` unresolved) to `477/477` (`unresolved=0`).
- `onnxruntime.dll`: executed entry point cleanly (`exit_code=0`, `EntryReturn`, `relocs=29,592`, `seh_entries=37,026`, `hle_errors=0`, `wall=320.02ms`).

### 3. `aristocratos/btop4win` `v1.0.5` (Apache-2.0, C++ system monitor)
- `btop4win.exe --version`: printed `btop4win version: 1.0.5` (`exit_code=0`, `223/223` imports, `hle_calls=6,136`, `wall=90.96ms`).
- `btop4win.exe --help`: printed full CLI options (`exit_code=0`, `hle_calls=6,144`, `wall=106.18ms`).

### 4. `kimwalisch/primesieve` `v13.0` (BSD-2-Clause, C++ fast prime sieve)
- `primesieve.exe --version`: printed `primesieve 13.0` (`exit_code=0`, `107/107` imports, `hle_calls=269`, `wall=56.49ms`).
- **Functional:** `primesieve.exe 1000000 --count` printed `Primes: 78498` (`exit_code=0`, `hle_calls=409`, `wall=45.07ms`); `primesieve.exe 1000 --nth-prime` printed `Nth prime: 7919` (`exit_code=0`, `hle_calls=392`, `wall=47.48ms`).

### 5. `kimwalisch/primecount` `v9.1` (BSD-2-Clause, C++ prime counting)
- `primecount.exe --version`: printed `primecount 9.1` (`exit_code=0`, `171/171` imports, `hle_calls=583`, `wall=76.70ms`).
- **Functional:** `primecount.exe 10000000` printed `664579` (`exit_code=0`, `hle_calls=681`, `wall=77.52ms`).

### 6. `microsoft/mimalloc` `v3.7.3` (MIT, C allocator utility `minject.exe`)
- **Unlocked by Batch 32:** import coverage moved from `68/69` (`1` unresolved: `strncat_s`) to `69/69` (`unresolved=0`).
- `minject.exe -?`: printed `minject: v1.4` usage (`exit_code=0`, `hle_calls=4`, `wall=34.88ms`).
- **Functional PE64 inspection:** `minject.exe -l ps_copy.exe` parsed the PE64 import table and printed `original imported modules (1):` / `0: KERNEL32.dll` (`exit_code=0`, `hle_calls=13`, `wall=37.72ms`).

### 7. `tree-sitter/tree-sitter` `v0.27.3` (MIT, Rust/C parser generator)
- `tree-sitter.exe --version`: printed `tree-sitter 0.27.3 (a1e07467b9bcfffe154936c496450ef0f7c0e80a)` (`exit_code=0`, `249/249` imports, `hle_calls=2,590`, `wall=212.75ms`).
- `tree-sitter.exe parse --help`: printed full parser usage (`exit_code=0`, `hle_calls=5,559`, `wall=272.58ms`).

### 8. `qdrant/qdrant` `v1.21.0` (Apache-2.0, Rust vector database)
- `qdrant.exe --version`: printed `qdrant 1.21.0` (`exit_code=0`, `271/271` imports, `81,668` relocs, `201,821` SEH entries, `wall=1,563.51ms`).
- `qdrant.exe --help`: printed full peer/server CLI usage (`exit_code=0`, `hle_calls=1,189`, `wall=1,755.77ms`).

### 9. `jj-vcs/jj` `v0.48.0` (Apache-2.0, Rust Jujutsu VCS)
- `jj.exe --version`: printed `jj 0.48.0-7c41378fabc3603d72c4b77fc3ab77cc0aab1412` (`exit_code=0`, `216/216` imports, `wall=788.92ms`).
- **Functional:** `jj.exe git init jjrepo` printed `Initialized repo in "jjrepo"` (`exit_code=0`, `hle_calls=1,106`, `wall=638.72ms`), and `jj.exe -R jjrepo status` printed `The working copy has no changes.` / `Working copy (@): mpkpsoms 3e4cc5bc` (`exit_code=0`, `hle_calls=2,961`, `wall=667.20ms`).

### 10. `Wilfred/difftastic` `0.72.0` (MIT, Rust structural diff)
- `difft.exe --version`: printed `Difftastic 0.72.0` (`exit_code=0`, `143/143` imports, `hle_calls=628`, `wall=276.96ms`).
- **Functional:** `difft.exe --color=never old.rs new.rs` parsed both Rust files and emitted the exact structural diff highlighting `// sum` and `return a + b;` (`exit_code=0`, `hle_calls=26,373`, `wall=418.70ms`).

### 11. `oxc-project/oxc` `oxlint_v1.100.0` (MIT, Rust JS/TS linter)
- `oxlint-x86_64-pc-windows-msvc.exe --version`: printed `Version: 1.100.0` (`exit_code=0`, `158/158` imports, `wall=395.34ms`).
- **Functional:** `oxlint-x86_64-pc-windows-msvc.exe sample.js` ran `96` rules across `24` threads and printed `Found 0 warnings and 0 errors. Finished in 16ms on 1 file` (`exit_code=0`, `hle_calls=3,011`, `wall=400.49ms`).

### 12. `sharkdp/numbat` `v1.24.0` (Apache-2.0, Rust unit-aware language)
- `numbat.exe --version`: printed `numbat 1.24.0` (`exit_code=0`, `187/187` imports, `wall=171.99ms`).
- **Functional:** `numbat.exe -e "100 km/h -> mph"` printed `62.1371 mph` (`exit_code=0`, `hle_calls=1,076,949`, `wall=4,654.18ms`); `numbat.exe -e "2^10 + 42"` printed `1066` (`exit_code=0`, `hle_calls=1,075,539`, `wall=4,255.00ms`).

### 13. `dprint/dprint` `0.67.2` (MIT, Rust pluggable formatter)
- `dprint.exe --version`: printed `dprint 0.67.2` (`exit_code=0`, `246/246` imports, `hle_calls=528`, `wall=768.27ms`).
- `dprint.exe --help`: printed full CLI subcommands (`exit_code=0`, `hle_calls=6,097`, `wall=649.83ms`).

### 14. `benbjohnson/litestream` `v0.5.22` (Apache-2.0, Go SQLite replication)
- `litestream.exe version`: printed `0.5.22` (`exit_code=0`, `50/50` imports, `284,318` relocs, `hle_calls=1,501`, `wall=699.63ms`).
- `litestream.exe --help`: printed full command list (`exit_code=0`, `hle_calls=1,474`, `wall=711.53ms`).

### 15. `a-h/templ` `v0.3.1118` (MIT, Go HTML template compiler)
- `templ.exe version`: printed `v0.3.1118` (`exit_code=0`, `50/50` imports, `104,502` relocs, `hle_calls=501`, `wall=202.42ms`).
- **Functional:** `templ.exe generate -f hello.templ` compiled `hello.templ` with `go.mod` into `hello_templ.go` (`1,777` B, `exit_code=0`, `hle_calls=538`, `wall=218.92ms`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`xo/usql` `v0.22.2` (`356/356` imports, `unresolved=0`):** Now passes Linux HLE import coverage completely, but fails during PE64 resource parsing in `al-loader` with `[parse error: pe64::resources] duplicate entry #1 in resource directory at 0x50`.
2. **`facebook/watchman` `v2026.12.28.00` (`776/776` imports, `unresolved=0`):** Now passes Linux HLE import coverage completely and executes `1,495` HLE calls (`hle_errors=0`) before throwing `CxxThrowException(.?AVsystem_error@std@@)` during startup initialization.
3. **`microsoft/mimalloc` `v3.7.3` `mimalloc.dll`:** Side-by-side companion `mimalloc-redirect.dll` imports 4 unresolved `ntdll.dll` exports (`LdrGetDllHandle`, `NtProtectVirtualMemory`, `RtlGetProcessHeaps`, `RtlQueryEnvironmentVariable`).
4. **`kimwalisch/primecount` `100000 --nth`:** While `primecount.exe 10000000` computed `664579` cleanly, `--nth` raised exception `558318403` (`RaiseException`) after `593` HLE calls.
5. **`bazelbuild/bazelisk` `v1.31.0` (`48/48` imports, `unresolved=0`):** Timed out awaiting online Bazel version resolution in offline mode.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test artifacts stayed strictly outside the repository under `/home/androtim/al-cache/tmp-batch32/` (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `uvatlas_uvatlastool.exe` | 832,560 | `a68db896360f4a4d85dd3c625ba74460c8ab78f76cba40bfa6e7b7acb1c34f84` | MIT |
| `onnxruntime_onnxruntime-win-x64-1.32.0.zip` | 96,945,131 | `aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127` | MIT |
| `btop4win_btop4win-x64.zip` | 1,040,818 | `8275899f02ddc82523f23356836a427c9bba996ca17ef24057a1020dbcd3e951` | Apache-2.0 |
| `watchman_watchman-v2026.12.28.00-windows.zip` | 28,815,396 | `be057cae985b45e6dc647b0c8fe669428b8fa1e9dce7b13814a8abea7d564f3e` | MIT |
| `primesieve_primesieve-13.0-win-x64.zip` | 310,585 | `e7118227e9b84e2b3c4bbbbb7001c797e631162bbc62c42b0c748437b5eb6de0` | BSD-2-Clause |
| `primecount_primecount-9.1-win-x64.zip` | 939,190 | `bb9b23bc3520fcc7ecbb63f16f4b23f33d2672aae776206ab3993c1b17c96cfd` | BSD-2-Clause |
| `mimalloc_mimalloc-v3.7.3-windows-x64.tar.gz` | 4,124,102 | `0c8faf89d13bf74de4be9f5681a6bed91bddde648452f2c83bc1b93e36296f4d` | MIT |
| `tree-sitter_tree-sitter-cli-windows-x64.zip` | 3,825,914 | `abe93e6f8c3ba46a35bea7abdb13c214c8c4699c9d38cfed5980c7c29b624081` | MIT |
| `qdrant_qdrant-x86_64-pc-windows-msvc.zip` | 32,905,601 | `204f52da70a6dc6b2efb8e28566a622c5cc5dad8b869578543d6c03c3677446a` | Apache-2.0 |
| `jj_jj-v0.48.0-x86_64-pc-windows-msvc.zip` | 11,395,756 | `aa752a2ec0f9c71495b7f8a2aaf26c0f5569597a2dcd42b9172089e2da4ca6c5` | Apache-2.0 |
| `difftastic_difft-0.72.0-x86_64-pc-windows-msvc.zip` | 8,907,291 | `7b6295a9a433ba79978b02ad4b4b27f955423b8eb379927409b9ff4e5156379e` | MIT |
| `oxlint_oxlint-x86_64-pc-windows-msvc.zip` | 6,651,412 | `0b79fe55dea486822cc6bf5abd77425720e0ec76638101cccec7ddf0ef1cc247` | MIT |
| `numbat_numbat-v1.24.0-x86_64-pc-windows-msvc.zip` | 2,791,968 | `450027111a5df0dd3ee4ce97a557c4847fc76b05851fccb9e26e875433084049` | Apache-2.0 |
| `dprint_dprint-x86_64-pc-windows-msvc.zip` | 11,830,744 | `7ea575c27b43c69df531bb77cf9ae81e907e7d0e339433a75c477c5a4c40375b` | MIT |
| `litestream_litestream-0.5.22-windows-x86_64.zip` | 18,972,686 | `ee5628ff131571d79a9c334a8d176ac46853fcdeed4ec65c92c316c725803077` | Apache-2.0 |
| `usql_usql-0.22.2-windows-amd64.zip` | 49,250,371 | `133f065d7cac3f94a86f27ed4ed4a3969cfcc4dea6ba5c292e5cf601fd749284` | MIT |
| `templ_templ_Windows_x86_64.tar.gz` | 6,457,986 | `07e66fdb9bcaf084e518cffcd2747a9ef122dca84f469402eef8d3fe714d6d39` | MIT |
| `bazelisk_bazelisk-windows-amd64.exe` | 11,806,208 | `19ec714cfaae7bffbf9379c4f19cf7f7b22fce7f2573950f6815cb0da977e398` | Apache-2.0 |

### Key Extracted Binaries and Verified Functional Outputs

- `uvatlas/uvatlastool.exe` (`832,560` B): `a68db896360f4a4d85dd3c625ba74460c8ab78f76cba40bfa6e7b7acb1c34f84`
- `onnxruntime/onnxruntime.dll` (`20,602,168` B): `348c3d29d6995eee37e3451825eaddb7ea7400be3afda6ca2286b12bc775f042`
- `btop4win/btop4win.exe` (`2,720,768` B): `6e260608b0977cc652edc7d63107a7c4e81778053c981a3df7c7cdeb4a80591f`
- `watchman/watchman.exe` (`56,335,360` B): `4e5416e424d23376e4144ec38223e925ac99d513b6133f8e50480ff2fd24baf2`
- `primesieve/primesieve.exe` (`745,472` B): `40074ef6d34002479c773529ff5fad8350ec4fd432f423cfd46f4c5baea615cf`
- `primecount/primecount.exe` (`2,386,432` B): `7481c1b40d2db70870e65e22cb48288be06d240fc86c9282705d1acc20cb7af5`
- `mimalloc/bin/mimalloc.dll` (`432,128` B): `f6197939943b588861f5de1a68f8ed1b8232bbf542e25a3bceb3f43f6deca1db`
- `mimalloc/bin/minject.exe` (`24,064` B): `951882964a3660d83cce7211888fed7f955ba7a44b81bf7b6482ec0ec9fb6672`
- `tree-sitter/tree-sitter.exe` (`9,883,136` B): `08cbb00e0073aa21f959df7020d483c422cbafd4c816b4af8115528a042281b3`
- `qdrant/qdrant.exe` (`92,239,872` B): `25a791043ca1e075b7a26022e641b91b71c870acdc713a3fdb721ca158b5ce86`
- `jj/jj.exe` (`33,720,320` B): `f138963c864b27e3fa5c203f0c45d55395d7e1c79f0e769b63a09ff0cf1d7bb8`
- `difftastic/difft.exe` (`88,182,272` B): `cf61797a609f14b338788f64804302b1775842ed63c34f83233413acf4e18a99`
- `oxlint/oxlint-x86_64-pc-windows-msvc.exe` (`15,470,592` B): `d4ad216fa0cc4347788a02a2a42e4932aa69b221984899f6b697d89519997b8d`
- `numbat/numbat.exe` (`6,611,968` B): `9d84ce83cedc3835bf17fd1b9c25596cebf1de2ddfe4b41764f87e5abc0deaea`
- `dprint/dprint.exe` (`36,086,272` B): `74222fc02e0ff384e53835394ef18b2605c650cb32b2ca492602a04a41f7237d`
- `litestream/litestream.exe` (`58,958,848` B): `ce8ca0fe0bf39d35aadf1e4540b05fc49abaf3c8ea3b475a45bd0a01fa5535f4`
- `usql/usql.exe` (`129,414,656` B): `13d5ad762881e4b68f90e8c454dc3d50ed695f2dd6b8c431dd1c3784c1db80b1`
- `templ/templ.exe` (`16,086,016` B): `c5f4a9fac71689eb8f1e39c63897eb852d797080537af9a6687f063483b60834`
- `bazelisk/bazelisk-windows-amd64.exe` (`11,806,208` B): `19ec714cfaae7bffbf9379c4f19cf7f7b22fce7f2573950f6815cb0da977e398`
- `func/uvout/tri_uv.obj` (`256` B): `6ca1df6fb112eb69cab7134b35ea105c4e6299b664e21d73f5cb764d88d52949`
- `func/hello_templ.go` (`1,777` B): `b00da7d5390e354329d3c37cb598a7b6f81b9b315d2d114b2ff9db4bdfdc56f4`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 3 -- -D warnings`: passed (`0` warnings; `15.72s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch32`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- WSL `rustc 1.100.1` (`/home/androtim/al-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 01s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch32`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`48.65s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.01s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-861`: passed.
  - `xtask devlog-check --root C:\AnotherLayer-wt-861`: passed.
