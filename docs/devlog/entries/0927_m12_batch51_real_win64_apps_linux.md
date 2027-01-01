# Entry #927: M12 Batch 51 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry927-m12-batch51`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **14 new documented Win64 OS/CRT/MSVC exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch51.rs` (zero duplicates with earlier batches, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `msvcp140.dll` and `msvcrt.dll | ucrtbase.dll`).

It live-verifies **8 strictly permissive (Apache-2.0 / MIT / BSD-3-Clause)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-50, unpacked strictly inside `/tmp/al_batch51/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning Intel C++ 3D ray tracing (`ospray` + `sycl7.dll` + `pi_win_proxy_loader.dll`), a classic C VM suite (`neko`), a Haskell/GHC compiler (`elm`), and 5 established Go infrastructure CLIs. Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `RenderKit/ospray` `v3.2.0` (`Apache-2.0`, Intel C++ 3D CPU/SIMD ray tracing engine suite):
   - **Unlocked all 14 missing `MSVCP140.dll` and `api-ms-win-crt-math-l1-1-0.dll` (`ucrtbase.dll`) exports** surfaced by `ospTestSuite.exe`, `ospMPIDistribTestSuite.exe`, `sycl7.dll`, and `pi_win_proxy_loader.dll`:
     - `pi_win_proxy_loader.dll`: static import coverage moved from `127/129` (`unresolved=2`) to **`129/129` (`unresolved=0`)** after adding `std::_Locinfo::_Getdays` and `std::_Locinfo::_Getmonths`.
     - `sycl7.dll`: static import coverage moved from `395/402` (`unresolved=7`) to **`400/402`** (`MSVCP140.dll` `153/153`, `api-ms-win-crt-math-l1-1-0.dll` `96/96`, leaving only the 2 sibling `pi_win_proxy_loader.dll` exports).
     - `ospTestSuite.exe`: static import coverage moved from `243/309` to **`250/309`** (`MSVCP140.dll` `76/76`, `unresolved=0` for all OS/CRT/MSVC/SYCL dependencies; remaining static entries are sibling `ospray*.dll`, `rkcommon.dll`, and `sycl7.dll` loaded dynamically).
     - `ospMPIDistribTestSuite.exe`: static import coverage moved from `242/287` to **`249/287`** (`MSVCP140.dll` `76/76`; only external Intel MPI `impi.dll` remains, which is not bundled in the release archive).
   - `ospConvertRawToAMR.exe --help`: `63/63` imports (`unresolved=0`), printed full adaptive mesh refinement usage manual (`38` relocs, `88` SEH entries, `24` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `34.44ms`).
   - `ospConvertRawToAMR.exe` (no args): printed `0 arguments provided, but 10 are needed` plus usage line (`25` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `32.15ms`).
   - `ospBenchmark.exe --help` (before unlocking `sycl7.dll`): printed the full benchmark manual and exited `exit_code=0 (crt_exit)` in `278.20ms` (`4,022` HLE calls, `hle_errors=0`, `wx_violations=0`) while logging `could not open module lib ospray_module_cpu: The specified procedure could not be found.`
   - `ospBenchmark.exe --help` (after unlocking `sycl7.dll` and `pi_win_proxy_loader.dll`): the missing-procedure error disappeared and `ospray_module_cpu.dll` now loads into CPU initialization (see Follow-Up Findings).
2. `elm/compiler` `0.19.3` (`BSD-3-Clause`, Haskell/GHC Elm compiler `elm.exe`):
   - `elm.exe --version`: printed `0.19.3` (`346/346`, `unresolved=0`, `301,314` relocs, `2` TLS callbacks, `1,405` SEH entries, `11,078` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `242.71ms`).
   - `elm.exe --help`: printed full command reference (`16,899` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `278.93ms`).
3. `docker/compose` `v5.8.1` (`Apache-2.0`, Go Docker Compose CLI):
   - `docker-compose-windows-x86_64.exe version`: printed `Docker Compose version v5.8.1` (`48/48`, `unresolved=0`, `144,536` relocs, `28,308` SEH entries, `1,202` HLE calls, `dyn_load=9`, `dyn_proc=25`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `254.45ms`).
   - `docker-compose-windows-x86_64.exe --help`: printed full usage and options (`1,193` HLE calls, `dyn_load=9`, `dyn_proc=26`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `258.23ms`).
4. `nats-io/nsc` `v2.16.0` (`Apache-2.0`, Go NATS operator/account JWT CLI):
   - `nsc.exe --version`: printed `nsc version 2.16.0` (`48/48`, `unresolved=0`, `64,086` relocs, `13,855` SEH entries, `501` HLE calls, `dyn_load=11`, `dyn_proc=26`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `143.01ms`).
   - `nsc.exe --help`: printed full command reference (`555` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `144.87ms`).
   - **Real cryptographic key generation:** `nsc.exe generate nkey --operator` generated a valid Ed25519 NATS operator seed (`S...`) and public key (`O...`) on Linux (`886` HLE calls, `bcryptprimitives.dll=5`, `dyn_load=12`, `dyn_proc=34`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `740.39ms`).
5. `seaweedfs/seaweedfs` `4.60` (`Apache-2.0`, Go distributed filesystem `weed.exe`, `184,070,656` B):
   - `weed.exe version`: printed `version 30GB 4.60 5bf9deb9ada88f2914da752299aea04c8de224f6 windows amd64` / `go: go1.27.4` (`50/50`, `unresolved=0`, `797,058` relocs, `166,419` SEH entries, `6,103` HLE calls, `dyn_load=20`, `dyn_proc=57`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,512.80ms`).
   - `weed.exe help`: printed full command list (`5,937` HLE calls, `dyn_load=20`, `dyn_proc=56`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,537.73ms`).
6. `jaegertracing/jaeger` `v2.23.0` (`Apache-2.0`, Go distributed tracing suite; 2 `.exe` targets):
   - `jaeger.exe version`: printed JSON version metadata (`gitVersion: v2.23.0`, `gitCommit: d723f91447f29a345c288f37eb8d1ce7807bc0be`, `50/50`, `unresolved=0`, `411,754` relocs, `73,620` SEH entries, `1,356` HLE calls, `dyn_load=14`, `dyn_proc=38`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `632.47ms`).
   - `jaeger.exe --help`: printed full Jaeger backend v2 CLI manual (`1,328` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `673.42ms`).
   - `example-hotrod.exe --help`: printed HotR.O.D. demo CLI manual (`48/48`, `unresolved=0`, `108,102` relocs, `22,115` SEH entries, `569` HLE calls, `dyn_load=8`, `dyn_proc=23`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `184.55ms`).
7. `oauth2-proxy/oauth2-proxy` `v7.15.6` (`MIT`, Go OAuth2 reverse proxy):
   - `oauth2-proxy.exe --version`: printed `oauth2-proxy v7.15.6 (built with go1.26.10)` (`48/48`, `unresolved=0`, `122,134` relocs, `33,988` SEH entries, `627` HLE calls, `dyn_load=8`, `dyn_proc=23`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `308.60ms`).
   - `oauth2-proxy.exe --help`: printed full flag manual (`682` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `307.18ms`).
8. `HaxeFoundation/neko` `v2-4-1` (`MIT`, C virtual machine and tools: `neko.exe`, `nekoc.exe`, `nekoml.exe`, `nekotools.exe`; **LGPL `mysql.ndll` deleted immediately upon unpacking**):
   - Static audit confirmed zero missing OS imports across all 4 executables and all permissive bundled `.dll`/`.ndll` modules (`gcmt-dll.dll` `82/82`, `unresolved=0`; `neko.exe`, `nekoc.exe`, `nekoml.exe`, `nekotools.exe`, `std.ndll`, `regexp.ndll`, `zlib.ndll`, `sqlite.ndll`, `ssl.ndll`, and `ui.ndll` have `unresolved=0` for all OS/CRT imports, with remaining entries strictly referencing sibling `neko.dll`).
   - Runtime execution hits a Boehm GC stack-scan boundary fault inside `gcmt-dll.dll+0xc9a0` (detailed under Follow-Up Findings).

### Skipped Archives During Intake

- `microsoft/vswhere` `3.1.7` (`MIT`, `vswhere.exe`, `469,456` B, SHA-256 `c54f3b7c9164ea9a0db8641e81ecdda80c2664ef5a47c4191406f848cc07c662`): deleted immediately during intake because the official release ships a 32-bit `PE32(x86)` binary (`mach=0x14c, opt=0x10b`), not Win64 PE64.
- `hasherezade/pe_to_shellcode` `v1.2` (`BSD-2-Clause`, `pe2shc.exe`, `273,408` B, SHA-256 `3d1771e7d3373e73a4c4f3a346bb6071549c5238c297af12acc5bb3cecbe3a78`): deleted immediately during intake because the official release ships a 32-bit `PE32(x86)` binary (`mach=0x14c, opt=0x10b`), not Win64 PE64.
- `HaxeFoundation/haxe` `4.3.7`: skipped before downloading because the Haxe compiler is licensed under `GPL-2.0-or-later`.
- `neko-2.4.1-win64/mysql.ndll` (`4,840,448` B, SHA-256 `d77528e2d3199c9970b61295a7d6e63a8bf76f37a186d4c09ec8944ef8da566a`): deleted immediately upon unpacking because Neko's bundled `LICENSE` states `mysql.ndll` links LGPL MariaDB Connector/C (all other Neko modules are MIT, Boehm GC, BSD, Zlib, or Apache-2.0 mbedTLS).
- `libsndfile/libsndfile` `1.2.2`: skipped before downloading (`LGPL-2.1`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch51.rs`)

Implemented **14 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`msvcp140.dll` (10):**
  - `std::codecvt<wchar_t, char, _Mbstatet>` (7): `do_always_noconv` (returns `0`), `do_encoding` (returns `0`), `do_max_length` (returns `4`), `do_unshift` (sets `*to_next = to`, returns `noconv = 3`), `do_in` (real pure-Rust UTF-8 to UTF-16 conversion with surrogate pairs and overlong/surrogate rejection), `do_out` (real pure-Rust UTF-16 to UTF-8 conversion with surrogate-pair decoding and lone-surrogate rejection), and `do_length` (exact byte count consumed for up to `count` UTF-16 code units).
  - `std::_Locinfo` (2): `_Getdays` and `_Getmonths` returning the standard MSVC `"C"` locale narrow day/month tables.
  - `std::ctype<char>` (1): `widen` (identity `char -> char` per Microsoft STL `"C"` locale).
- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`, 4):**
  - `_fdpcomp` (IEEE 754 bitmask comparison: `_FP_LT = 1`, `_FP_EQ = 2`, `_FP_GT = 4`, `0` on NaN).
  - `fdimf` (positive difference `max(x - y, 0.0f)` with NaN propagation).
  - `lgammaf` and `tgammaf` (pure-Rust `f64` Lanczos approximation with `g = 7`, `n = 9` and Euler reflection formula for `x < 0.5`, covering zeros, negative integers, infinities, and NaN).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`RenderKit/ospray` `v3.2.0` post-unlock CPU initialization loop:** After `human_cpp_batch51` resolved all 14 missing `MSVCP140.dll` and `api-ms-win-crt-math-l1-1-0.dll` imports, `ospray_module_cpu.dll` -> `embree4.dll` -> `sycl7.dll` -> `pi_win_proxy_loader.dll` no longer fails with `The specified procedure could not be found.`, and `ospBenchmark.exe --help` prints its full manual before burning 100% CPU (`real=15.00s user=15.00s sys=0.12s maxrss=167732KB`, timeout `RC=124`). Profiling whether `sycl7.dll` / `pi_win_proxy_loader.dll` `DllMain` or `tbb12.dll` enters a spin loop will unlock end-to-end execution of `ospTestSuite.exe` and `ospTutorial*.exe`.
2. **`HaxeFoundation/neko` `v2-4-1` Boehm GC stack-scan boundary fault:** Disassembling `gcmt-dll.dll+0xc9a0` (`mov rcx, QWORD PTR [rbx]`; `add rbx, 8`; `cmp rbx, rdi`; `jbe 0xc9a0`) shows Boehm GC scanning the guest stack up to `rdi` and faulting reading the unmapped page right past `RSP` (`0x...2000`). Checking `TEB.StackBase` / `VirtualQuery` region sizing for the guest main thread stack should unlock all four Neko executables (`neko.exe`, `nekoc.exe`, `nekoml.exe`, `nekotools.exe`).
3. **`ospConvertRawToAMR.exe` real conversion:** Passing valid CLI arguments (`vol_8x8x8.raw float 8 8 8 2 4 2 1.0 amr_out`) throws `std::runtime_error` (`0xe06d7363`) after 15 HLE calls (`29.42ms`, `hle_errors=0`); likely parameter validation or path format handling inside the sample tool.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch51/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `ospray-3.2.0.x86_64.windows.zip` | 131,773,535 | `4347890fad2243c84056a4c1449e2c48f0d99d4cdae18f6649612f367018aeba` | Apache-2.0 |
| `neko-2.4.1-win64.zip` | 3,868,460 | `3902933da42320e8bc04dbee07959ee9ff09a7848e9af48072396400cc3618c9` | MIT (LGPL `mysql.ndll` deleted) |
| `elm-0.19.3-windows-x64.gz` | 8,474,793 | `02d827be1d8489dbe53aaf5f923cb1f580aed257a9a8b642ff04bbe625572507` | BSD-3-Clause |
| `docker-compose-windows-x86_64.exe` | 34,348,032 | `7a0e8c884521adfb5dbf7c6250f89172cd7f5cb68ce284c401cc3fe1a116f988` | Apache-2.0 |
| `nsc-windows-amd64.zip` | 6,252,641 | `af48f28b7b35e894d479df9c6e86797658a4d5e50f24abd4244eb260a5303c6f` | Apache-2.0 |
| `seaweedfs_4.60_windows_amd64.zip` | 57,551,886 | `71d244f991f903e403da20dfea3b9a1c4019592a2964b82155c186e693d351d5` | Apache-2.0 |
| `jaeger-2.23.0-windows-amd64.zip` | 66,669,747 | `56eccf9d72df52b65fc1bcbe0cb3c9cd566681de99274f1e8ecf07a7f9bf9f4c` | Apache-2.0 |
| `oauth2-proxy-v7.15.6.windows-amd64.tar.gz` | 20,394,759 | `2939f7230b1cccf932ba15a4cdcf1dca328dfc6077d9a14a881317d87c5cf253` | MIT |

### Extracted Key PE64 Binaries

- `ospray/bin/ospTestSuite.exe` (`2,212,992` B): `6d9f613a9fe9169b8122879b8a67e1adc0e1e674ca7d0ace908b980a2f5ac901`
- `ospray/bin/ospMPIDistribTestSuite.exe` (`881,792` B): `5989844f4cf09c395f5cbf8157d68009b5dab82b4213b4a2dacbb9d7c66e00ef`
- `ospray/bin/ospBenchmark.exe` (`536,704` B): `34be523cfe67eee1841ebaa87e8ff24c53bcf40a3003fb4ed48c173f28307c50`
- `ospray/bin/ospConvertRawToAMR.exe` (`38,528` B): `bd48a0717cdf3cf4080b576626c3d14c1a73a5e3b79b5319e92e927fc93715d4`
- `ospray/bin/ospTutorial.exe` (`26,240` B): `23c76c70d9955aef69c3a2b5ab7d329b4fccc3e86225040365a82e077a356a9f`
- `ospray/bin/ospTutorialCpp.exe` (`45,696` B): `3b99393edfb8712814833759877833de0c451af9a2e0f6b4c332662cac5d9374`
- `ospray/bin/ospTutorialAsync.exe` (`28,800` B): `e6458fef6f2dc13941136da4c232df7b21590ea565dfdf514aec2fba099e1d57`
- `ospray/bin/sycl7.dll` (`4,600,960` B): `81ebeaaa87781f1bc0f1d5bf84cd16f89c2d9721a4b322afb584d8836bdbff6a`
- `ospray/bin/pi_win_proxy_loader.dll` (`95,360` B): `d06e6535ddc39cc983e8a092e5f9a5b0db67e5d5e3df0610500322d9e54a500b`
- `elm/elm.exe` (`34,455,552` B): `704429bc7b78a435b41936c3cc9370780ea2bbff4e5104ebba392f0774353963`
- `compose/docker-compose-windows-x86_64.exe` (`34,348,032` B): `7a0e8c884521adfb5dbf7c6250f89172cd7f5cb68ce284c401cc3fe1a116f988`
- `nsc/nsc.exe` (`15,617,024` B): `d857ed9e3c90f2afe890cc1c11b052c89f68ef2588b9da638b9cf3c4ef14e038`
- `seaweedfs/weed.exe` (`184,070,656` B): `606bde5d0ab91cf9c38c68931afaa212b789b61e7952e725ecaa6a75fea853a7`
- `jaeger/jaeger.exe` (`115,407,872` B): `be0b2dab260d7722f6e772b7a3cb94c34c8c1d21abe6bb0476ada997478743a8`
- `jaeger/example-hotrod.exe` (`29,035,520` B): `6fef580399e4bd5134110f409482016b84831989c3aee3ea68c636f9235f59df`
- `oauth2_proxy/oauth2-proxy.exe` (`43,927,552` B): `843e61eafd7ce8ad2f257dbb45cbc132abc1bdacef10e514e4fac4af66a5dea7`
- `neko/neko.exe` (`45,568` B): `e9d9962024cb55278e21e476243fe43fe9fb0841822cac7d885688b867a547a2`
- `neko/nekoc.exe` (`241,664` B): `8277135c71b7184db8dd772ff52fbfaf0c0cc76235a3c8fccd93bcc67d8f943e`
- `neko/nekoml.exe` (`369,664` B): `1bf235bee24d2782902ffb0184a5a8bd7b92004d7737153ecf90c3ac576a4ac7`
- `neko/nekotools.exe` (`117,760` B): `977a179d4dd0993ed6e6f38f1c89099a2964a73633b0d63fed83a7489d3db0bd`
- `neko/gcmt-dll.dll` (`173,056` B): `1768a7ea2abd4dd56d2d2abf762a14493b6204c5655e008bb0ce67f9760d859b`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`FMT_PASS`, `0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`CLIPPY_PASS`, `0` warnings; `44.54s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch51`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`9.08s` incremental after `mod.rs` fix).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2249` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch51` removed inside WSL and verified absent (`CLEANUP_OK`).
