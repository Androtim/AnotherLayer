# Entry #887: M12 Batch 39 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry887-m12-batch39-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **10 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch39.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs` with two minimal `pub(super)` visibility widenings in `human_cpp_batch2.rs` and `human_cpp_batch32.rs`), unlocking live Linux execution across **2 major real-world C++ binaries**:

- `kuzudb/kuzu` `v0.11.3` (`MIT`, C++ embedded graph database with Cypher query engine): **`lgamma`, `?in_avail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JXZ`, and `_set_se_translator` unlocked `kuzu.exe` (`327/330` -> `330/330`, `unresolved=0`)**, printing `Kuzu 0.11.3` (`exit_code=0`, `crt_exit`, `598` HLE calls), creating a real **3,215,360 B persistent graph database (`kuzu_disk_db`) on disk** with `Person` node and `Knows` relationship tables (`353,635` HLE calls), and querying the persisted graph in a separate follow-up process returning `Alice | Bob | 2024` (`exit_code=0`, `274,313` HLE calls, `hle_errors=0`).
- `cloudflare/workerd` `v1.20261229.1` (`Apache-2.0`, 113.5 MB C++/V8 Cloudflare Workers JS/Wasm runtime): **`?_Locinfo_ctor@_Locinfo@std@@SAXPEAV12@PEBD@Z`, `?_Locinfo_dtor@_Locinfo@std@@SAXPEAV12@@Z`, `_Getcoll`, `_Getctype`, `_Tolower`, `_Toupper`, and `__RTCastToVoid` unlocked `workerd.exe` (`534/541` -> `541/541`, `unresolved=0`)**, printing `workerd 2026-12-29` / `v8 16.1.169.4`, full `--help`, and `serve -h` (`exit_code=0`, `ExitProcess`, `287,921` SEH entries, `124,744` relocs, `hle_errors=0`).

It live-verifies **16 strictly permissive (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause / BSL-1.0)** official, unmodified Windows x64 open-source releases (**18 distinct `.exe` binaries**, zero overlap with Batches 1-38, unpacked strictly inside `/tmp/m12_batch39/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C++, C++/V8, D (DMD64), LLVM LLD, Haskell/GHC, Go, and Rust MSVC. Every verified run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `kuzudb/kuzu` `v0.11.3` (`MIT`, C++ embedded graph DB + Cypher): **unlocked `327/330` -> `330/330`**, persisted `3,215,360` B `kuzu_disk_db`, queried `Alice | Bob | 2024` across processes (`exit_code=0`, `crt_exit`, `274,313` HLE calls)
2. `cloudflare/workerd` `v1.20261229.1` (`Apache-2.0`, 113.5 MB C++/V8 Workers runtime): **unlocked `534/541` -> `541/541`**, `workerd 2026-12-29` / `v8 16.1.169.4`, `--help`, and `serve -h` (`exit_code=0`, `ExitProcess`, `1,627..1,788` HLE calls)
3. `dlang/dmd` `v2.114.0` (`BSL-1.0`, D compiler suite, 2 verified tools: `dmd.exe` + `lld-link.exe`): **compiled `hello_al.d` with `std.stdio` to a real 49,750 B AMD64 COFF object file `hello_al.obj`** (magic `0x8664`, `exit_code=0`, `101,931` HLE calls) plus `lld-link.exe --version` (`LLD 9.0.0`, `exit_code=0`, `2,744` HLE calls)
4. `uiua-lang/uiua` `0.19.1` (`MIT`, Rust stack-based array language): evaluated `calc.ua` printing `45` and `42` (`exit_code=0`, `crt_exit`, `2,851` HLE calls) and formatted `fmt_test.ua` in place (`Sum ← /+⇡10`, `exit_code=0`, `1,601` HLE calls)
5. `elm/compiler` `0.19.3` (`BSD-3-Clause`, Haskell/GHC Elm compiler): `--version` (`0.19.3`), `--help`, and `make --help` (`exit_code=0`, `crt_exit`, `346/346` imports, `301,314` relocs, `11,195..16,899` HLE calls)
6. `nats-io/nsc` `v2.16.0` (`Apache-2.0`, Go NATS JWT/NKey CLI): generated real operator key `al_op`, `SYS` account + user creds, and signed `al_acc` account JWT across 13 files under `nsc_store/` (`exit_code=0`, `746..946` HLE calls)
7. `fairwindsops/pluto` `v5.24.7` (`Apache-2.0`, Go Kubernetes deprecation detector): `version` (`exit_code=0`) and real YAML scan of `dep.yaml` detecting deprecated/removed `extensions/v1beta1 Deployment legacy-app` with JSON output (`exit_code=3` as documented for removed APIs found, `1,103` HLE calls)
8. `open-telemetry/opentelemetry-collector-releases` `v0.167.0` (`Apache-2.0`, Go OpenTelemetry Collector): `--version` (`0.167.0`, `exit_code=0`, `1,147` HLE calls) and real YAML schema validation of `otel.yaml` (`exit_code=1` as documented for unknown `debug` exporter, `1,161` HLE calls)
9. `tidwall/tile38` `1.39.0` (`MIT`, Go geospatial database suite, 2 verified tools): `tile38-cli.exe --help` (`exit_code=0`, `296` HLE calls) and `tile38-benchmark.exe -h` (`exit_code=0`, `321` HLE calls)
10. `dagger/dagger` `v1.0.1` (`Apache-2.0`, Go CI/CD engine, `102.2 MB`, `394,176` relocs): `version` (`exit_code=0`, `2,009` HLE calls)
11. `charmbracelet/soft-serve` `v0.12.4` (`MIT`, Go Git server): `--version` (`soft version v0.12.4 (52ba4c8)`, `exit_code=0`, `1,979` HLE calls)
12. `charmbracelet/melt` `0.6.2` (`MIT`, Go SSH key backup/restore): `--help` (`exit_code=0`, `408` HLE calls)
13. `projectdiscovery/naabu` `v2.8.0` (`MIT`, Go port scanner): `-version` (`exit_code=0`, `2,131` HLE calls)
14. `sigoden/dufs` `v0.49.0` (`Apache-2.0`, Rust file server): `--version` and `--help` (`exit_code=0`, `1,803..5,155` HLE calls)
15. `dalance/procs` `v0.14.12` (`MIT`, Rust process viewer): `--version` (`0.14.12`, `exit_code=0`, `606` HLE calls)
16. `atuinsh/atuin` `v18.30.1` (`MIT`, Rust shell history server): `--version`, `--help`, and `default-config` full TOML output (`exit_code=0`, `1,602..2,454` HLE calls)

Additional analyzed targets (`factor/factor`, `contour-terminal/contour`, `imsnif/bandwhich`, `svenstaro/genact`, and companion D tools) are recorded under Follow-Up Findings below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch39.rs`)

Implemented **10 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`. Reused existing repo helpers via minimal `pub(super)` visibility widenings on `human_cpp_batch32::lgamma_f64` and `human_cpp_batch2::{ASCII_CTYPE_TABLE, read_indirect_char_ptr, read_indirect_end_ptr}`:

- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`) (1 export):**
  - `lgamma`: delegates directly to the pure-Rust Lanczos `human_cpp_batch32::lgamma_f64` implementation.
- **`msvcp140.dll` (7 exports):**
  - `?in_avail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JXZ`: reads `gptr()` and `egptr()` via `human_cpp_batch2::{read_indirect_char_ptr, read_indirect_end_ptr}` and returns `egptr - gptr` when buffered characters remain, otherwise `0`.
  - `?_Locinfo_ctor@_Locinfo@std@@SAXPEAV12@PEBD@Z`: zero-initializes the 0x68-byte MSVC x64 `std::_Locinfo` struct.
  - `?_Locinfo_dtor@_Locinfo@std@@SAXPEAV12@@Z`: safe no-op destructor matching `human_cpp_batch2::hle_locinfo_dtor`.
  - `_Getcoll`: returns the 16-byte MSVC x64 `_Collvec` (`page=0`, `locale_name=null`) via hidden sret pointer in `RCX`.
  - `_Getctype`: returns the 32-byte MSVC x64 `_Ctypevec` (`page=0`, `table=ASCII_CTYPE_TABLE`, `delfl=0`, `locale_name=null`) via hidden sret pointer in `RCX`.
  - `_Tolower` / `_Toupper`: ASCII `"C"`-locale case conversion preserving `EOF` (`-1`) and non-ASCII values.
- **`vcruntime140.dll` (2 exports):**
  - `_set_se_translator`: per-thread `thread_local!` callback slot returning the previous translator pointer per Microsoft CRT docs.
  - `__RTCastToVoid`: MSVC x64 `dynamic_cast<void*>(inptr)` reading `RTTICompleteObjectLocator` (`signature == 1`, `cdOffset == 0`) at `vptr[-1]` and subtracting `offset` safely.

## Live-Verified Batch 39 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `kuzudb/kuzu` `v0.11.3` (MIT, C++ embedded graph database with Cypher engine)
- **Unlocked by Batch 39:** `lgamma`, `basic_streambuf<char>::in_avail`, and `_set_se_translator` moved `kuzu.exe` from `327/330` to `330/330` (`unresolved=0`).
- `kuzu.exe --version`: printed `Kuzu 0.11.3` (`exit_code=0`, `crt_exit`, `27,568` relocs, `32,521` SEH entries, `hle_calls=598`, `wall=275.09ms`).
- **Functional persistent graph database + Cypher query:**
  - In-memory run (`kuzu.exe :memory:`): created `Person` and `Knows` tables, inserted nodes and edge (`exit_code=0`, `crt_exit`, `hle_calls=345,969`, `wall=8,011.73ms`).
  - On-disk write run (`kuzu.exe kuzu_disk_db`): created persistent `kuzu_disk_db` (`3,215,360` B, SHA-256 `1fbcf9c6723c37e7375a2ca4a4f6b9cf646c2dfd5b079eb13e88a7b2a97663de`, `exit_code=0`, `crt_exit`, `hle_calls=353,635`, `wall=8,813.10ms`).
  - Cross-process read query (`MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS src, b.name AS dst, k.since AS since;`): returned `Alice | Bob | 2024` (`exit_code=0`, `hle_calls=274,313`, `wall=6,883.30ms`).

### 2. `cloudflare/workerd` `v1.20261229.1` (Apache-2.0, C++/V8 Cloudflare Workers runtime)
- **Unlocked by Batch 39:** `_Locinfo_ctor`, `_Locinfo_dtor`, `_Getcoll`, `_Getctype`, `_Tolower`, `_Toupper`, and `__RTCastToVoid` moved `workerd.exe` (`113.5 MB`) from `534/541` to `541/541` (`unresolved=0`).
- `workerd.exe --version`: printed `workerd 2026-12-29` / `v8 16.1.169.4` (`exit_code=0`, `ExitProcess`, `124,744` relocs, `287,921` SEH entries, `hle_calls=1,627`, `wall=1,680.99ms`).
- `workerd.exe --help` and `serve -h`: printed full CLI docs (`exit_code=0`, `hle_calls=1,616` and `1,788`, `wall=1,842.52ms` and `1,784.81ms`).

### 3. `dlang/dmd` `v2.114.0` (BSL-1.0, D programming language compiler suite)
- `dmd.exe --version`: printed `DMD64 D Compiler v2.114.0` (`exit_code=0`, `152/152` imports, `46,528` relocs, `hle_calls=2,017`, `wall=176.23ms`).
- **Functional D compilation to AMD64 COFF:** `dmd.exe -conf=sc_al.ini -Isrc\druntime\import -Isrc\phobos -c -of=hello_al.obj hello_al.d` compiled full `std.stdio` code into `hello_al.obj` (`49,750` B, COFF magic `6486bc00` = AMD64 `0x8664`, SHA-256 `04addc42d25cace3fa46b81ff2b070aa67f85fa3caab46e403eb223b76b38918`, `exit_code=0`, `hle_calls=101,931`, `wall=740.92ms`).
- `lld-link.exe --version`: printed `LLD 9.0.0` (`exit_code=0`, `177/177` imports, `58,764` relocs, `45,279` SEH entries, `hle_calls=2,744`, `wall=421.67ms`).

### 4. `uiua-lang/uiua` `0.19.1` (MIT, Rust stack-based array language)
- `uiua.exe --version`: printed `uiua 0.19.1` (`exit_code=0`, `423/423` imports, `118,724` SEH entries, `hle_calls=1,042`).
- **Functional array evaluation + formatting:**
  - `uiua.exe run --no-color calc.ua` (`&p /+ ⇡10`, `&p × 6 7`): printed `45` and `42` (`exit_code=0`, `crt_exit`, `hle_calls=2,851`, `wall=1,141.80ms`).
  - `uiua.exe fmt fmt_test.ua`: formatted `Sum←/+⇡10` in place to `Sum ← /+⇡10` (`23` B, SHA-256 `8838956f6df63cb9c0df5df8bb7c6f6232245210db30e05f9ab43db026424e88`, `exit_code=0`, `hle_calls=1,601`, `wall=1,182.14ms`).

### 5. `elm/compiler` `0.19.3` (BSD-3-Clause, Haskell/GHC Elm compiler)
- `elm.exe --version`: printed `0.19.3` (`exit_code=0`, `crt_exit`, `346/346` imports, `301,314` relocs, `hle_calls=11,195`, `wall=408.78ms`).
- `elm.exe --help` and `make --help`: exited `0` (`crt_exit`, `hle_calls=16,899` and `16,502`).

### 6. `nats-io/nsc` `v2.16.0` (Apache-2.0, Go NATS account/JWT CLI)
- `nsc.exe --version`: printed `nsc version 2.16.0` (`exit_code=0`, `48/48` imports, `hle_calls=618`).
- **Functional key generation + JWT signing:**
  - `-H nsc_store add operator --name al_op --sys`: generated operator key, `SYS` account, user creds (`exit_code=0`, `hle_calls=946`, `wall=247.72ms`).
  - `-H nsc_store add account --name al_acc`: generated and signed account JWT (`exit_code=0`, `hle_calls=746`, `wall=215.23ms`), writing 13 files under `nsc_store/`.

### 7. `fairwindsops/pluto` `v5.24.7` (Apache-2.0, Go Kubernetes deprecation detector)
- `pluto.exe version`: printed `Version:5.24.7 Commit:34b8b64abd66f0360a16b66c6101e03e1e648910` (`exit_code=0`, `hle_calls=1,244`).
- **Functional YAML deprecation scan:** `pluto.exe detect-files -d dep.yaml -o json` emitted structured JSON identifying `extensions/v1beta1 Deployment legacy-app` (`deprecated: true`, `removed: true`, `replacement-api: apps/v1`, `exit_code=3` as documented for removed APIs found, `hle_calls=1,103`, `wall=417.67ms`).

### 8. `open-telemetry/opentelemetry-collector-releases` `v0.167.0` (Apache-2.0, Go OpenTelemetry Collector)
- `otelcol-otlp.exe --version`: printed `otelcol-otlp version 0.167.0` (`exit_code=0`, `hle_calls=1,147`, `wall=439.08ms`).
- **Functional YAML config validation:** `otelcol-otlp.exe validate --config=otel.yaml` parsed YAML and rejected unknown exporter type `debug` with valid list `[otlphttp otlp_grpc otlp otlp_http]` (`exit_code=1` as documented, `hle_calls=1,161`, `wall=523.79ms`).

### 9-16. Additional Verified Batch 39 Tools (`exit_code=0`, `unresolved=0`, `hle_errors=0`)
- `tidwall/tile38` `1.39.0` (`MIT`, Go geospatial DB): `tile38-cli.exe --help` (`47/47`, `hle_calls=296`) and `tile38-benchmark.exe -h` (`48/48`, `hle_calls=321`).
- `dagger/dagger` `v1.0.1` (`Apache-2.0`, Go CI/CD engine, `102.2 MB`): `version` (`50/50`, `394,176` relocs, `hle_calls=2,009`).
- `charmbracelet/soft-serve` `v0.12.4` (`MIT`, Go Git server): `--version` (`48/48`, `109,608` relocs, `hle_calls=1,979`).
- `charmbracelet/melt` `0.6.2` (`MIT`, Go SSH key backup): `--help` (`46/46`, `hle_calls=408`).
- `projectdiscovery/naabu` `v2.8.0` (`MIT`, Go port scanner): `-version` (`48/48`, `151,304` relocs, `hle_calls=2,131`).
- `sigoden/dufs` `v0.49.0` (`Apache-2.0`, Rust file server): `--version` and `--help` (`153/153`, `hle_calls=1,803..5,155`).
- `dalance/procs` `v0.14.12` (`MIT`, Rust process viewer): `--version` (`143/143`, `hle_calls=606`).
- `atuinsh/atuin` `v18.30.1` (`MIT`, Rust shell history server): `--version`, `--help`, and `default-config` TOML output (`215/215`, `hle_calls=1,602..2,454`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`factor/factor` `0.102` (`BSD-2-Clause`, C++ Factor VM):** Resolves all `132/132` imports (`unresolved=0`) and runs `115,664` HLE calls (`hle_errors=0`) before printing `Unexpected error during shutdown!` and exiting `255` (`ExitProcess`). Needs focused Factor image/shutdown debugging.
2. **`contour-terminal/contour` `v0.9.0` (`Apache-2.0`, C++/Qt6 terminal emulator):** Companion `contour-extension-host.exe` resolves all `207/207` imports (`unresolved=0`, `crt_exit`, `exit_code=70` when launched directly). Main `contour.exe` resolves OS Win32/DXGI/DWrite/COMCTL/OLE/Shell imports cleanly while missing 1 OS math export (`api-ms-win-crt-math-l1-1-0.dll!_dpcomp`) plus side-by-side Qt6/Cairo/FreeType/HarfBuzz/OpenSSL/yaml-cpp DLLs.
3. **`dlang/dmd` `v2.114.0` companion tools:** `dmd.exe` compiled full `std.stdio` D source to `hello_al.obj` cleanly, while `-betterC` exited `1` expecting `object.d` on the search path; `rdmd.exe`, `dub.exe`, and `dustmite.exe` resolved `100%` of imports (`unresolved=0`, `hle_errors=0`) and exited `1` on `--help`/`--version`; `ddemangle.exe` exited `1` with `std.socket.SocketOSException (Win32 error 0x276C)` during D runtime `std.socket` static init.
4. **`kuzudb/kuzu` `v0.11.3` `--help`:** `--version` and full Cypher graph workloads exit `0` (`crt_exit`), while `--help` throws `args::Help` C++ exception (`0xE06D7363`), matching CLI11 `CallForHelp` in Entries #872 and #884.
5. **`charmbracelet/melt` `0.6.2` backup mode:** `--help` exits `0`, while `melt.exe test_ed25519` timed out at `30s` reading the SSH key/terminal.
6. **`imsnif/bandwhich` `v0.23.1`:** Depends on 10 Npcap kernel-driver `packet.dll` exports (`PacketAllocatePacket`, etc.), so it was skipped.
7. **`svenstaro/genact` `v1.6.0`:** Fails PE64 `.pdata` validation (`RUNTIME_FUNCTION[1] has end_rva 0x29747106 < begin_rva 0xfe57c569`), matching `miniserve` in Entry #879.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch39/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `kuzu_cli-windows-x86_64.zip` | 4,756,955 | `78e9590a1d92486bfc59e5b7e98b363429e3a514fca082958f96c49857448103` | MIT |
| `dmd.2.114.0.windows.7z` | 35,844,741 | `e9f3664d070e2465e09e8e00979c9c4c136c7fff7ca94d73f6768aec50e7b4c1` | BSL-1.0 |
| `factor-windows-x86-64-0.102.zip` | 61,314,203 | `6652b33bdd2bdc39f74def92f9fa03bc5658c6f263220720a3b9e42a6794f40c` | BSD-2-Clause |
| `workerd-windows-64.gz` | 39,580,886 | `11bf8415c19ebcd7f5bff7ba837d8032579425e7bf8a4d1af7ae2b29f8c6d663` | Apache-2.0 |
| `contour-0.9.0.10351-win64.zip` | 77,638,983 | `aaa597c7f56b3eda2ead1e5350db548b4ff9a8edad43feca034fa56c2a39f8b7` | Apache-2.0 |
| `elm-0.19.3-windows-x64.gz` | 8,474,793 | `02d827be1d8489dbe53aaf5f923cb1f580aed257a9a8b642ff04bbe625572507` | BSD-3-Clause |
| `tile38-1.39.0-windows-amd64.zip` | 42,503,961 | `ce43eed42d0ba4a2aaac2a961d2ca117ba284822619063f11446177d927bb794` | MIT |
| `uiua-bin-x86_64-pc-windows-msvc.zip` | 24,288,024 | `76d33594c4acec0f1a3ee749981c0b675e99b70ca7d2523660842ddeca033702` | MIT |
| `dagger_v1.0.1_windows_amd64.zip` | 34,788,498 | `6da4d1c50e4db4a5d10f6572fba7572b7bc9a18a379cd905b99193960ee8b0a7` | Apache-2.0 |
| `otelcol-otlp_0.167.0_windows_amd64.tar.gz` | 14,466,259 | `370d2232306a1285c78284b772edb3b4aa6515655f64c6939c0e5f8243b9199e` | Apache-2.0 |
| `nsc-windows-amd64.zip` | 6,252,641 | `af48f28b7b35e894d479df9c6e86797658a4d5e50f24abd4244eb260a5303c6f` | Apache-2.0 |
| `soft-serve_0.12.4_Windows_x86_64.zip` | 11,564,075 | `120af747596a55b241cd1fbff5923d913c578b1e39720a0cb894908c9ff72ee3` | MIT |
| `melt_0.6.2_Windows_x86_64.zip` | 3,511,593 | `26eeae944b9e50b1487fc2c7d86a6aaf57109346072d1574fcf2295fc9f4dd91` | MIT |
| `pluto_5.24.7_windows_amd64.tar.gz` | 11,051,708 | `c44305defdd71014da05123a634fe59bee29d2841b341c0d33815b58f5ce4013` | Apache-2.0 |
| `naabu_2.8.0_windows_amd64.zip` | 11,766,072 | `ac93f42a05882be3c15dd19e367cd0776ca083af5f9ba1777b0b34c225207ef3` | MIT |
| `dufs-v0.49.0-x86_64-pc-windows-msvc.zip` | 2,092,269 | `c51a2d4e8c7d6a95dba28ea37c83036e1c94a6a8c3c5a31ad656d1eca4bcd4f5` | Apache-2.0 |
| `procs-v0.14.12-x86_64-windows.zip` | 1,571,894 | `4928c399ae78ee82f99139a5629077b8d90a58599d834584dd4e613cb60c83d0` | MIT |
| `atuin-server-x86_64-pc-windows-msvc.zip` | 4,273,840 | `fae09300504e7553914002b1835a5487ea8f7f0894773cda7dadcbe893276f6c` | MIT |
| `bandwhich-v0.23.1-x86_64-pc-windows-msvc.zip` | 1,416,546 | `684d87acfd0fa808700500c2d4ced2a60be222dd86adc671035ad7b84c42cda4` | MIT |
| `genact-1.6.0-x86_64-pc-windows-msvc.exe` | 1,000,960 | `3cb0c7059786e8110d837675f0ec9a2178609c56f3b1aa1d2b773f8cb9bcfb61` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/kuzu/kuzu.exe` (`13,487,616` B): `16896db017427cd79920871188c1bb863bc7a5761e508e7ee1a83363089be027`
- `bin/workerd/workerd.exe` (`113,559,040` B): `befb0458338c89d9e6d57eb71703cc35601b2db5b08031839be0e6c80b518e8f`
- `bin/dmd/dmd2/windows/bin64/dmd.exe` (`7,807,488` B): `18416dc9625bd11bf0fdd88c3e530da054e3889ad9b9257e0c53bbfb9508e174`
- `bin/dmd/dmd2/windows/bin64/lld-link.exe` (`21,905,408` B): `da4ff34d9f176f859ba427eee0626da44698ef2f17e1028cd60b8bcf802867eb`
- `bin/dmd/dmd2/windows/bin64/rdmd.exe` (`1,321,472` B): `876f6c76308b8e0901c45a782a1e2b9382db6d9c65c64c44a891f41784065460`
- `bin/dmd/dmd2/windows/bin64/dub.exe` (`4,836,352` B): `0b418ad8e5d39563dfa051b39d208ef1b844a5360ad9a5d1347c1b00d6ef20c3`
- `bin/dmd/dmd2/windows/bin64/dustmite.exe` (`1,618,432` B): `7eeb059aa2ff47eeee2821b92f9a31ba457c63019fbdf794ff7012086051d47d`
- `bin/dmd/dmd2/windows/bin64/ddemangle.exe` (`1,081,856` B): `5d0b804c1f4bf75831bf8cb97eabd681712a8e6ad6c76bb4879697293a9e2c08`
- `bin/factor/factor/factor.exe` (`836,448` B): `db180fee6c4d3daf06d8192e061a662dd24336fc8d6d2ce6c0db9097abcbbc85`
- `bin/contour/contour-0.9.0.10351-win64/bin/contour.exe` (`20,170,752` B): `558bcfe12866e95d82aa920343bb1543bcbdaf1cec77a60b8ddad4b2b9c4f0f5`
- `bin/contour/contour-0.9.0.10351-win64/bin/contour-extension-host.exe` (`12,573,696` B): `515385dfa9a78f3160115557809179de6b553d8a0e380b3094b8f4b6ef1520e6`
- `bin/elm/elm.exe` (`34,455,552` B): `704429bc7b78a435b41936c3cc9370780ea2bbff4e5104ebba392f0774353963`
- `bin/tile38/tile38-1.39.0-windows-amd64/tile38-cli.exe` (`5,639,680` B): `e6861132dd5d0ba3f3be18a0931c4a1c949cee5f0cbf0a304b2009389f38e4da`
- `bin/tile38/tile38-1.39.0-windows-amd64/tile38-benchmark.exe` (`6,574,080` B): `990daddc3a75ca552785671074b3e20bbb4eebd3d1529f31c39b9a273d9701db`
- `bin/uiua/uiua.exe` (`63,860,736` B): `915fa8ec7970919c58d37977d513a3ffa43f2040b60aaef47debafa2c3ddc88b`
- `bin/dagger/dagger.exe` (`102,177,792` B): `248b400241da29b3cba439b0b0a2b39932acbb6972a36514eb2e2c21b0ea500a`
- `bin/opentelemetry_collector_releases/otelcol-otlp.exe` (`41,316,864` B): `4f2f1200524d84d3ba4263acfd876f614f124e816d2bf7d926fe9c9b29db4baa`
- `bin/nsc/nsc.exe` (`15,617,024` B): `d857ed9e3c90f2afe890cc1c11b052c89f68ef2588b9da638b9cf3c4ef14e038`
- `bin/soft_serve/soft-serve_0.12.4_Windows_x86_64/soft.exe` (`31,447,040` B): `7c80fc284525712f2f640d0935aa64507f0ab85bab5b63b15f6dec0ed00ff272`
- `bin/melt/melt_0.6.2_Windows_x86_64/melt.exe` (`9,007,616` B): `b85c586f62dc0a0947e559f8b38ba352ef37115745460ec3680ff077d89007e3`
- `bin/pluto/pluto.exe` (`32,844,288` B): `e28e219ee268a4b01802fa563a9965eda93a7a8bbfd84f3ad551e93b8f97db57`
- `bin/naabu/naabu.exe` (`33,849,856` B): `2867cdfafa95160c2123cd778da571032a25f48bbc5c9e83149fbb3ca590b1d8`
- `bin/dufs/dufs.exe` (`4,352,000` B): `e558ad0272a7b445380ff006c76c796879368258b202db64d9d7887c2cebe323`
- `bin/procs/procs.exe` (`4,200,448` B): `3c561388a113b648a022a8654b4155344152794c73c57057aa0a31915ddc0b30`
- `bin/atuin/atuin-server.exe` (`9,495,040` B): `fb88e37a2cd84ff942bf63303928c4532944fecc29d4d2251d8019b5205db863`
- `bin/bandwhich/bandwhich.exe` (`3,510,784` B): `021ce3871686d268bcb198ff4f2cfd9f66300700f522e702e8ada9ee65e2a635`
- `bin/genact/genact-1.6.0-x86_64-pc-windows-msvc.exe` (`1,000,960` B): `3cb0c7059786e8110d837675f0ec9a2178609c56f3b1aa1d2b773f8cb9bcfb61`
- `work/kuzu_disk_db` (`3,215,360` B): `1fbcf9c6723c37e7375a2ca4a4f6b9cf646c2dfd5b079eb13e88a7b2a97663de`
- `dmd2/hello_al.obj` (`49,750` B): `04addc42d25cace3fa46b81ff2b070aa67f85fa3caab46e403eb223b76b38918`
- `work/fmt_test.ua` (`23` B): `8838956f6df63cb9c0df5df8bb7c6f6232245210db30e05f9ab43db026424e88`
- `work/otel.yaml` (`203` B): `51432cb9bd5a387ef00cef26ae8a1391669c5cec081ec959b9aded535edd4946`
- `work/dep.yaml` (`97` B): `a68b911e15cc9bdffdd3e1818f7c87d172108ea18db4ac5f9c95982eee929724`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `43.45s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch39`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 27s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch39`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-887`: `PASS` (`2071` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-887`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/m12_batch39` removed inside WSL and verified absent (`CLEANUP_OK`).
