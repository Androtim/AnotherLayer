# Entry #872: M12 Batch 35 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry872-m12-batch35-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **30 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch35.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`, including a new `"xmllite.dll"` arm and 12 verified `wldap32.dll` ordinal aliases), unlocking 100% Linux HLE import coverage for `mamba-org/micromamba-releases` `2.10.0-1` (`BSD-3-Clause`, C++ conda/libsolv/libcurl/libarchive package manager):

- `mamba-org/micromamba-releases` `2.10.0-1` (`BSD-3-Clause`): **unlocked `694/724` -> `724/724` (`unresolved=0`)** across 27 DLLs, executed **100,656 HLE calls** (`hle_errors=0`, `exit_code=0`, `crt_exit`), booted `libmamba 2.10.0` + `libcurl/8.24.0` + `libarchive 3.8.11` + `WinLDAP` + `xmllite/system`, and printed full environment info.

It live-verifies **19 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-34, unpacked strictly inside `/tmp/m12_batch35/` in WSL and removed completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C++, C/SDL3/FFmpeg, Go, CGO/SQLite, Rust/C WebAssembly, and MinGW-GNU toolchains. Every verified run reported `exit_code=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `mamba-org/micromamba-releases` `2.10.0-1` (`BSD-3-Clause`, C++ package manager): **unlocked `694/724` -> `724/724`**, `info` (`exit_code=0`, `100,656` HLE calls)
2. `wasmerio/wasmer` `v7.6.0` (`MIT`, Rust/C WebAssembly runtime, `83.2 MB` + `wasmer-headless.exe` `13.2 MB`): compiled and ran `add.wasm` (`20+22=42`, `100+234=334`, `exit_code=0`)
3. `Genivia/ugrep` `v7.8.5` (`BSD-3-Clause`, C++ AVX2/PCRE2-JIT search): JSON regex search across C++ and Rust + `ugrep-indexer.exe` wrote binary index `._UG#_Store` (`411` B, `exit_code=0`)
4. `Genymobile/scrcpy` `v5.2` (`Apache-2.0`, C/SDL3/FFmpeg): `--version` (linked SDL `3.4.22`) and `--help` (`exit_code=0`, `crt_exit`)
5. `esimov/caire` `v1.6.1` (`MIT`, Go content-aware seam-carving image resizer): resized `64x64` `sample.png` to valid `48x48` `caire_out.png` (`1,166` B, `exit_code=0`)
6. `esimov/triangle` `v2.0.1` (`MIT`, Go Delaunay triangulation image renderer): generated `154` triangles from `77` points into `tri_out.svg` (`18,729` B, `exit_code=0`)
7. `noborus/trdsql` `v1.2.3` (`MIT`, Go + CGO SQLite SQL-on-CSV): SQL `GROUP BY` + `SUM` query on `data.csv` writing `result.json` (`art=42`, `eng=42`, `91` B, `exit_code=0`)
8. `smallstep/cli` `v0.31.1` (`Apache-2.0`, Go crypto/PKI toolkit): SHA-256 digest and ECDSA P-256 keypair (`key.pub` `178` B, `key.priv` `227` B, `exit_code=0`)
9. `google/yamlfmt` `v0.21.0` (`Apache-2.0`, Go YAML formatter): `-version` and `-in messy.yaml` (`exit_code=0`)
10. `sharkdp/diskus` `v0.9.0` (`Apache-2.0`, Rust MinGW-GNU disk usage analyzer): `src_proj` byte count (`701`, `exit_code=0`)
11. `Byron/gitoxide` `v0.62.0` (`Apache-2.0`, Rust git toolchain `gix.exe` + `ein.exe`): `--version` on both binaries (`exit_code=0`)
12. `orhun/git-cliff` `v2.14.2` (`Apache-2.0`, Rust changelog generator): `--version` and `--help` (`exit_code=0`)
13. `prefix-dev/pixi` `v0.87.0` (`BSD-3-Clause`, Rust package manager, `92.9 MB`): `--version` and `--help` (`exit_code=0`)
14. `tealdeer-rs/tealdeer` `v1.9.1` (`Apache-2.0`, Rust tldr client): `--version` and `--help` (`exit_code=0`)
15. `cloudflare/cloudflared` `2026.12.2` (`Apache-2.0`, Go tunnel client, `56.0 MB`): `--version` and `--help` (`exit_code=0`)
16. `zyedidia/eget` `v1.3.4` (`MIT`, Go release binary manager): `--version` and `--help` (`exit_code=0`)
17. `ffuf/ffuf` `v2.3.0` (`MIT`, Go HTTP fuzzer): `-V` and `-h` (`exit_code=0`)
18. `gokcehan/lf` `r42` (`MIT`, Go terminal file manager): `-version` and `-help` (`exit_code=0`)
19. `jesseduffield/lazydocker` `v0.25.2` (`MIT`, Go Docker TUI): `--version` and `--help` (`exit_code=0`)

Additional probes (`boyter/cs`, `microsoft/DirectXTK12` `MakeSpriteFont.exe`, `scrcpy`'s 32-bit `adb.exe`, and `wasmer inspect`) are documented under Follow-Up Findings.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch35.rs`)

Implemented **30 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` (plus a new `"xmllite.dll"` arm) in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ucrtbase.dll` / `msvcrt.dll` (3 exports):**
  - `mbtowc`: delegates to `cli_batch7_ext::hle_crt_mbtowc_l` with a null locale pointer.
  - `strtold`: parses optional whitespace, sign, `inf`/`infinity`/`nan`, decimal mantissa, and exponent into `f64` (matching Win64 MSVC `long double`) and writes `endptr`.
  - `iswgraph`: Unicode non-control, non-whitespace graphic wide-character predicate.
- **`kernel32.dll` / `kernelbase.dll` (1 export):**
  - `QueryActCtxSettingsW`: validates pointers, clears `*pdwWrittenOrRequired`, and reports `ERROR_SXS_KEY_NOT_FOUND` (14007).
- **`msvcp140.dll` (5 exports):**
  - `_Stolx`: signed 32-bit integer parser across bases `0` and `2..=36` with `ERANGE` overflow clamping and `endptr` output.
  - `?narrow@?$ctype@D@std@@QEBADDD@Z`: narrow `ctype<char>` pass-through.
  - `?putback@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@D@Z`: conservative stream reference return.
  - `?sgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JPEAD_J@Z`: reads from MSVC x64 `basic_streambuf` indirect get-area slots (`0x38` `_IGnext`, `0x50` `_IGcount`).
  - `?get@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$istreambuf_iterator@DU?$char_traits@D@std@@@2@V32@0AEAVios_base@2@AEAHPEAUtm@@DD@Z`: sets `ios_base::failbit` and copies `first` into the x64 hidden-return `istreambuf_iterator<char>` slot.
- **`msvcp140_atomic_wait.dll` (6 exports, matched against `microsoft/STL` `__msvc_tzdb.hpp` and `tzdb.cpp`):**
  - `__std_calloc_crt`, `__std_free_crt`: layout-tracked zeroed allocations via Rust `std::alloc` so frees always pass the exact matching `Layout`.
  - `__std_tzdb_get_time_zones`, `__std_tzdb_delete_time_zones`: returns a static UTC `StdTzdbTimeZonesInfo` record (`_Err = _Success`, `_Num_time_zones = 1`, `_Names = ["UTC"]`).
  - `__std_tzdb_get_leap_seconds`, `__std_tzdb_delete_leap_seconds`: matches `microsoft/STL` `stl/src/tzdb.cpp` by zeroing `*current_reg_ls_size` and returning null.
- **`shell32.dll` (2 exports):**
  - `#680`: ordinal alias to `gui_apps_ext::hle_is_user_an_admin`.
  - `ShellExecuteExA`: sandboxed handler validating `SHELLEXECUTEINFOA.cbSize >= 112`, setting `hInstApp = SE_ERR_ACCESSDENIED` and `ERROR_ACCESS_DENIED`, and returning `0`.
- **`wldap32.dll` (12 ordinal aliases verified against Wine `wldap32.spec` and forwarded to `cli_batch9_ext`):**
  - `#14` (`ldap_set_optionW`), `#73` (`ldap_bind_sW`), `#117` (`ldap_err2stringA`), `#127` (`ldap_first_attributeW`), `#133` (`ldap_get_dnW`), `#142` (`ldap_get_values_lenW`), `#145` (`ldap_initW`), `#147` (`ldap_memfreeW`), `#167` (`ldap_next_attributeW`), `#208` (`ldap_search_sW`), `#216` (`ldap_simple_bind_sW`), `#219` (`ldap_sslinitW`).
- **`xmllite.dll` (1 export):**
  - `CreateXmlWriter`: validates `ppvObject`, clears `*ppvObject`, and returns `E_NOTIMPL`.

## Live-Verified Batch 35 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `mamba-org/micromamba-releases` `2.10.0-1` (BSD-3-Clause, C++ package manager)
- **Unlocked by Batch 35:** Linux HLE import coverage moved from `694/724` (`30` unresolved across 8 DLLs) to `724/724` (`unresolved=0`) across 27 DLLs.
- **Functional environment inspection:** `micromamba-win-64.exe info` executed **100,656 HLE calls** (`hle_errors=0`, `wall=533.27ms`, `exit_code=0`, `crt_exit`), booted `libmamba 2.10.0`, `libcurl/8.24.0 Schannel zlib/1.3.2 libpsl/0.23.1 libssh2/1.11.1 WinLDAP`, `libarchive 3.8.11 zlib/1.3.2 bz2lib/1.0.8 libzstd/1.6.0 xmllite/system cng/2.0 libb2/bundled`, reported `x86_64_v3` and `win-64`, and resolved sandbox `envs` / `package cache` paths.

### 2. `wasmerio/wasmer` `v7.6.0` (MIT, Rust/C WebAssembly runtime)
- `wasmer.exe --version`: printed `wasmer 7.6.0` (`exit_code=0`, `433/433` imports, `102,552` relocs, `178,640` SEH entries, `hle_calls=13,849`, `wall=1,138.59ms`).
- Companion `wasmer-headless.exe --version`: printed `wasmer 7.6.0` (`exit_code=0`, `270/270` imports, `hle_calls=14,143`, `wall=249.80ms`).
- **Functional WebAssembly execution:** compiled and executed synthetic 41-byte `add.wasm` (`(func (export "add") (param i32 i32) (result i32) ...)`):
  - `wasmer.exe run add.wasm --invoke add 20 22` -> printed `42` (`exit_code=0`, `hle_calls=23,336`).
  - `wasmer.exe run add.wasm --invoke add 100 234` -> printed `334` (`exit_code=0`, `hle_calls=23,289`, `wall=1,191.66ms`).

### 3. `Genivia/ugrep` `v7.8.5` (BSD-3-Clause, C++ AVX2/PCRE2-JIT search)
- `ugrep.exe --version`: printed `ugrep 7.8.5 WIN64 +avx2; -P:pcre2jit; -z:zlib,bzip2,lzma,lz4,zstd,7z,tar/pax/cpio/zip` (`exit_code=0`, `150/150` imports, `hle_calls=20,398`, `wall=113.39ms`).
- **Functional JSON regex search:** `ugrep.exe -rn --json ANOTHERLAYER_TOKEN src_proj` matched both `src_proj\math.rs` (line 2) and `src_proj\vec.cpp` (line 2) (`exit_code=0`, `hle_calls=27,571`).
- **Functional indexing:** `ugrep-indexer.exe -f src_proj` built binary index `src_proj/._UG#_Store` (`411` B, SHA-256 `31f56d8ab57d8c60b718b2e302a26b5b1988ac62072f03959d28a4a41038f6ef`, `exit_code=0`, `hle_calls=269`).

### 4. `Genymobile/scrcpy` `v5.2` (Apache-2.0, C/SDL3/FFmpeg)
- `scrcpy.exe --version`: printed `scrcpy 5.2` and `SDL: 3.4.22 / 3.4.22` (`exit_code=0`, `crt_exit`, `hle_calls=257`, `wall=226.00ms`).
- `scrcpy.exe --help`: printed full CLI options (`exit_code=0`, `crt_exit`, `hle_calls=1,147`).

### 5. `esimov/caire` `v1.6.1` (MIT, Go content-aware seam-carving image resizer)
- **Functional PNG seam-carving resize:** `caire.exe -preview=false -in sample.png -out caire_out.png -width 48 -height 48` resized `64x64` `sample.png` (`8,553` B) into valid `48x48` PNG `caire_out.png` (`1,166` B, SHA-256 `f7d7dcf48e117f7d734e8ce9481e6d2482200fc38980400459ef36c8cb744500`, `exit_code=0`, `hle_calls=479`, `wall=117.13ms`).

### 6. `esimov/triangle` `v2.0.1` (MIT, Go Delaunay triangulation image renderer)
- **Functional triangulation rendering:** `triangle.exe -in sample.png -out tri_out.svg -pts 120` produced `154 triangles generated out of 77 points` and wrote `tri_out.svg` (`18,729` B, SHA-256 `65e94ec1eb7917d0dc9642037a19a6ab43394e6b4db2e7bd2a180a3b904689d8`, `exit_code=0`, `hle_calls=5,578`).

### 7. `noborus/trdsql` `v1.2.3` (MIT, Go + CGO SQLite SQL-on-CSV)
- `trdsql.exe -version`: printed `trdsql version v1.2.3` (`exit_code=0`, `171/171` imports).
- **Functional SQL query:** `trdsql.exe -ih -ojson -out result.json "SELECT dept, SUM(score) AS total FROM data.csv GROUP BY dept ORDER BY dept"` wrote exact JSON `[{"dept":"art","total":42},{"dept":"eng","total":42}]` into `result.json` (`91` B, SHA-256 `73042756088e8ee642d12a59681d60acadc4a0e9e23ed48b0297ced5e926e97f`, `exit_code=0`, `hle_calls=874`, `wall=140.28ms`).

### 8. `smallstep/cli` `v0.31.1` (Apache-2.0, Go crypto/PKI toolkit)
- `step.exe version`: printed `Smallstep CLI/0.31.1 (windows/amd64)` (`exit_code=0`, `50/50` imports, `201,256` relocs).
- **Functional SHA-256 digest:** `step.exe crypto hash digest --alg sha256 data.csv` printed `87b1f08170e9370426c015f739fc7e2d662b6fb7b03fc1166ac9cb4befcef051  data.csv` (`exit_code=0`, `hle_calls=1,259`).
- **Functional ECDSA keypair generation:** `step.exe crypto keypair key.pub key.priv --no-password --insecure --force` generated `key.pub` (`178` B, SHA-256 `cba15e5ac2de7e4b3d81a6ca6dc365c6005b56cd7dfcaa8727dcf90c20e0f4a4`) and `key.priv` (`227` B, SHA-256 `1918ce93b64ac7d8a77a5d9a8bfbfc5472f67c9d5e320b7470fed217c006a188`) (`exit_code=0`, `hle_calls=1,485`, `wall=330.46ms`).

### 9. `google/yamlfmt` `v0.21.0` (Apache-2.0, Go YAML formatter)
- `yamlfmt.exe -version`: printed `yamlfmt 0.21.0 (21ca532)` (`exit_code=0`, `46/46` imports).
- `yamlfmt.exe -in messy.yaml`: exited `0` (`hle_calls=311`).

### 10. `sharkdp/diskus` `v0.9.0` (Apache-2.0, Rust MinGW-GNU disk usage analyzer)
- `diskus.exe --version`: printed `diskus 0.9.0` (`exit_code=0`, `111/111` imports, `hle_calls=189`, `wall=41.40ms`).
- **Functional directory sizing:** `diskus.exe src_proj` computed and printed `701` (`exit_code=0`, `crt_exit`, `hle_calls=21,922`, `wall=107.76ms`).

### 11. `Byron/gitoxide` `v0.62.0` (Apache-2.0, Rust git toolchain)
- `gix.exe --version`: printed `gix v0.62.0` (`exit_code=0`, `366/366` imports, `64,737` SEH entries).
- `ein.exe --version`: printed `ein v0.62.0` (`exit_code=0`, `309/309` imports, `hle_calls=541`, `wall=159.92ms`).

### 12. `orhun/git-cliff` `v2.14.2` (Apache-2.0, Rust changelog generator)
- `git-cliff.exe --version` and `--help`: printed `git-cliff 2.14.2` and full CLI usage (`exit_code=0`, `303/303` imports, `hle_calls=8,063`).

### 13. `prefix-dev/pixi` `v0.87.0` (BSD-3-Clause, Rust package manager)
- `pixi.exe --version` and `--help`: printed `pixi 0.87.0` and full CLI overview (`exit_code=0`, `327/327` imports, `249,285` SEH entries, `hle_calls=2,098`, `wall=1,454.26ms`).

### 14. `tealdeer-rs/tealdeer` `v1.9.1` (Apache-2.0, Rust tldr client)
- `tealdeer-windows-x86_64-msvc.exe --version` and `--help`: printed `tealdeer 1.9.1` and full CLI options (`exit_code=0`, `156/156` imports, `hle_calls=3,051`, `wall=75.04ms`).

### 15. `cloudflare/cloudflared` `2026.12.2` (Apache-2.0, Go tunnel client)
- `cloudflared-windows-amd64.exe --version` and `--help`: printed `cloudflared version 2026.12.2 (built 2026-12-17T05:15 UTC)` and full usage (`exit_code=0`, `89/89` imports, `hle_calls=3,273`).

### 16. `zyedidia/eget` `v1.3.4` (MIT, Go release binary manager)
- `eget.exe --version` and `--help`: printed `eget version 1.3.4` and full usage (`exit_code=0`, `45/45` imports, `hle_calls=308`).

### 17. `ffuf/ffuf` `v2.3.0` (MIT, Go HTTP fuzzer)
- `ffuf.exe -V` and `-h`: printed `ffuf version: 2.3.0` and full options (`exit_code=0`, `48/48` imports, `hle_calls=478`).

### 18. `gokcehan/lf` `r42` (MIT, Go terminal file manager)
- `lf.exe -version` and `-help`: printed `r42` and full usage (`exit_code=0`, `48/48` imports, `hle_calls=353`).

### 19. `jesseduffield/lazydocker` `v0.25.2` (MIT, Go Docker TUI)
- `lazydocker.exe --version` and `--help`: printed `Version: 0.25.2` and full flags (`exit_code=0`, `46/46` imports, `hle_calls=575`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`mamba-org/micromamba-releases` CLI11 `--version` / `--help`:** While `micromamba-win-64.exe info` ran cleanly with `exit_code=0` (`100,656` HLE calls), `--version` and `--help` exited with `3765269347` (`CxxThrowException(.?AVCallForVersion@CLI@@)` / `.?AVCallForHelp@CLI@@`) because CLI11 uses C++ exceptions for early help/version exit.
2. **`boyter/cs` `v3.2.0` (`50/50` imports):** Ran `6,073` HLE calls on search before panicking inside Go `syscall.AcceptEx` (`Failed to load mswsock.dll: The specified module could not be found.`), pointing to dynamic `LoadLibrary("mswsock.dll")` support for `AcceptEx`.
3. **`wasmerio/wasmer` `v7.6.0` `inspect`:** While `wasmer.exe run add.wasm --invoke add` succeeded (`42`, `334`, `exit_code=0`), `wasmer.exe inspect add.wasm` printed `Backend used to parse the module: v8` / `Type: wasm` / `Size: 41 B` and aborted (`rc=-6`).
4. **`noborus/trdsql` stdout close:** Writing to a file (`-out result.json`) exited `0`, whereas writing to stdout still printed the exact JSON (`art=42`, `eng=42`) before logging `close /dev/stdout: Win32 error 0x000005B4` (`exit_code=1`).
5. **32-bit companion/candidate binaries skipped:** `microsoft/DirectXTK12` `MakeSpriteFont.exe` is 32-bit .NET CLR (`mach=0x14c`, `clr=8200`) and `scrcpy`'s bundled `adb.exe` is 32-bit PE32 (`mach=0x14c`).

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch35/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `ugrep-windows-x64.zip` | 2,080,630 | `4887e305ff06e5510ee4e3c7da8b7928b59042b379717027aea1aec19b28204f` | BSD-3-Clause |
| `scrcpy-win64-v5.2.zip` | 11,573,683 | `f5f70ed1f7fa09577f1b6d79743623bfd52f325c5e4d3c37eec6771d8234e0fa` | Apache-2.0 |
| `micromamba-win-64.exe` | 11,867,136 | `6435d25936a58e4c23c83429f5e9d925405929725a10107aa2c6b38527eadb79` | BSD-3-Clause |
| `caire-1.6.1-windows-amd64.zip` | 9,791,719 | `6cd50d17e7a2cbabb99b93635e1b7cf3e883feb3b56bae577975be83bd82342c` | MIT |
| `triangle-2.0.1-windows-amd64.zip` | 7,434,049 | `87f040979bde7998837f2f6a2714cf69ded781e83ea168eab3b8db403ef3d7d7` | MIT |
| `lf-windows-amd64.zip` | 2,408,423 | `13bb576b02373610dbcfb97e483272198a1b94cada66298a302954d87613465c` | MIT |
| `yamlfmt_0.21.0_Windows_x86_64.tar.gz` | 2,015,541 | `07f80ce5d741eb4b0a9380ac78a19c7cb5bd44e2a9a47a5a04839e3ba54dd463` | Apache-2.0 |
| `trdsql_v1.2.3_windows_amd64.zip` | 8,430,616 | `03d6aa5a593511e8c0a75eb235a161aa8305f5ab2b1b1ac039ed800cab27d823` | MIT |
| `step_windows_amd64.zip` | 15,458,977 | `1d0d54073d1c4812a542731cc88312c1e43095c224b9dce7cf4dbf775e0c9b04` | Apache-2.0 |
| `cloudflared-windows-amd64.exe` | 56,006,800 | `6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264` | Apache-2.0 |
| `eget-1.3.4-windows_amd64.zip` | 2,872,728 | `27ffb63d5e2e17a829653a4c65a9412fe45fae2be56478167e3b89aaa8ffe899` | MIT |
| `cs_Windows_x86_64.zip` | 7,301,472 | `930c5f2eb7d83071bd055d1ed623e9bc59b55ef653fb32439759668732464daf` | MIT |
| `lazydocker_0.25.2_Windows_x86_64.zip` | 5,057,965 | `facae8869c1bf144468191c563002162273a2c2761f052659170530cae3fa8a9` | MIT |
| `ffuf_2.3.0_windows_amd64.zip` | 4,497,208 | `091c8a22d0c7fbe07d343b3ae2c213dbd37b38a8a2ed40631fcd3128ea1764fb` | MIT |
| `gitoxide-lean-v0.62.0-x86_64-pc-windows-msvc.zip` | 15,289,079 | `0101250e038fb185050437b0eee1ff4e04189ae49608ec12173ed02e2219f488` | Apache-2.0 |
| `git-cliff-2.14.2-x86_64-pc-windows-msvc.zip` | 7,428,304 | `6ece2112b3f4af462190ecbea4aeb1315fff6af415629b597f84319073c31131` | Apache-2.0 |
| `pixi-x86_64-pc-windows-msvc.zip` | 35,460,068 | `1228849939ff63824c5747942f3b18afa6d8daca3803eab22e34f7e9a0587420` | BSD-3-Clause |
| `diskus-v0.9.0-x86_64-pc-windows-gnu.zip` | 392,408 | `80f116817cb30c7f748424b605a2990471afb2fef06b0cce91468c6182f6d69c` | Apache-2.0 |
| `tealdeer-windows-x86_64-msvc.exe` | 3,695,104 | `f75a3e4b43e7b03d30bac88eccf928af90b8993cd354fe207aec1c643910736f` | Apache-2.0 |
| `MakeSpriteFont.exe` | 41,816 | `781538f053eea39b00108aef7f703dbc77e6fc77855afa4b46083464956c15d2` | MIT |
| `wasmer-windows-amd64.tar.gz` | 196,624,565 | `0b30ee80ea6e629d4fc9160dd5fbbb40ecd1ecb964edba5d9ca07c43f591a8f5` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `ugrep.exe` (`2,008,576` B): `23cc20071e53fbd562ca556784f65836941f262fd3de51e8078dd4112d6e7787`
- `ugrep-indexer.exe` (`697,856` B): `e64ebfbfdd5fe2c1a5d3da413129fddc584475494a9e6bcf38ad2f5044f44c0e`
- `scrcpy.exe` (`815,877` B): `ab93971344fe2a46b50fd8417337abe10c86e1fd1d8f9f585a7edc9ef7b36c56`
- `micromamba-win-64.exe` (`11,867,136` B): `6435d25936a58e4c23c83429f5e9d925405929725a10107aa2c6b38527eadb79`
- `caire.exe` (`18,046,976` B): `78d301e6ef39e3dce426c89f991b23a5374935c58f24c191c3849058dde5aab4`
- `triangle.exe` (`13,518,336` B): `ef43a203931019fb3ce47b6bd77cbf7ac059840f0958cadd88f8bff925a153c5`
- `lf.exe` (`6,052,352` B): `addea5de4d3f1deeb781791bafdb8c1eeeecf863f51bd3531b8bcedb13a0b3a6`
- `yamlfmt.exe` (`4,911,104` B): `24e901b6b37084da07f5ca09458d1b9d40e40cd950985dcb42aeeb72f9e9e549`
- `trdsql.exe` (`22,428,304` B): `da83ecfa48151847e0fc8158163fb13adc422fba86a3cbc0ca86a203a0f27bb8`
- `step.exe` (`45,338,624` B): `5399cf64b45b649dde568737c5583de053f9e6d4ed715a792609f262edba2cad`
- `cloudflared-windows-amd64.exe` (`56,006,800` B): `6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264`
- `eget.exe` (`6,745,088` B): `92574c5751809cd68a0d26265798330cddc40b04b78b82cc832e7881ef79fdde`
- `cs.exe` (`18,868,736` B): `3c47a75f37e0e5d575697c04b9758d99b08fc1471375d69a575b9512aa697154`
- `lazydocker.exe` (`13,271,552` B): `eb80bc1c504d74d98053d49e4b8b5cfc66d972ec627b0fc798147aaa096ecd1d`
- `ffuf.exe` (`10,944,000` B): `fc037eb381e871ef416f9097380eee5daf8d8c99c7af6a7ef3880748f89ed1ea`
- `gix.exe` (`29,259,776` B): `976cda8885feeee02ca9f406a12ef3c873861f8551d3209c77dd433460e0143c`
- `ein.exe` (`8,984,576` B): `61f4e0f7c4202996e01ce4f7a99c76774a8e7282d458bd0d5faeeef0545c9693`
- `git-cliff.exe` (`15,245,824` B): `c65ba98a7323a10e1ce524f0c952c432ff7057a25eff8690eb19bb5c31825a9c`
- `pixi.exe` (`92,876,568` B): `b0d7245399db59479916cf5a0e888e9488a010aaa7dd0eef098021ae89a1b42e`
- `diskus.exe` (`821,760` B): `00042f7d51f088c141a766c59a7aa505deb89f02ccd490b891e26eab54c79281`
- `tealdeer-windows-x86_64-msvc.exe` (`3,695,104` B): `f75a3e4b43e7b03d30bac88eccf928af90b8993cd354fe207aec1c643910736f`
- `wasmer.exe` (`83,246,592` B): `8d474ba455ba9d47a48816dc38c1b66adc68c1ba56e7c7415d330671f49fbcc6`
- `wasmer-headless.exe` (`13,220,864` B): `7be63ea2736802bf44564245b66d80974137d4c2fcb64704ba6bb4d50c36deb3`
- `work/caire_out.png` (`1,166` B, `48x48`): `f7d7dcf48e117f7d734e8ce9481e6d2482200fc38980400459ef36c8cb744500`
- `work/tri_out.svg` (`18,729` B): `65e94ec1eb7917d0dc9642037a19a6ab43394e6b4db2e7bd2a180a3b904689d8`
- `work/result.json` (`91` B): `73042756088e8ee642d12a59681d60acadc4a0e9e23ed48b0297ced5e926e97f`
- `work/key.pub` (`178` B): `cba15e5ac2de7e4b3d81a6ca6dc365c6005b56cd7dfcaa8727dcf90c20e0f4a4`
- `work/key.priv` (`227` B): `1918ce93b64ac7d8a77a5d9a8bfbfc5472f67c9d5e320b7470fed217c006a188`
- `work/src_proj/._UG#_Store` (`411` B): `31f56d8ab57d8c60b718b2e302a26b5b1988ac62072f03959d28a4a41038f6ef`
- `work/add.wasm` (`41` B): `f61fd62f57c41269c3c23f360eeaf1090b1db9c38651106674d48bc65dba88ba`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `30.63s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch35`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 10s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch35`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-872`: `PASS` (`2014` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-872`: `PASS` (`48` progress/trace files validated).
