# Entry #884: M12 Batch 38 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry884-m12-batch38-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **11 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch38.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs` with three minimal `pub(super)` visibility widenings in `cli_batch22_ext.rs`, `godot_msvcrt_gdi_final.rs`, and `human_cpp_batch7.rs`), unlocking live Linux execution across **5 major C++, Zig, Rust, and OCaml binaries**:

- `ERGO-Code/HiGHS` `v1.16.1` (`MIT`, C++ linear/MIP optimization solver): **`MSVCP140.dll!?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z` unlocked `highs.exe` (`259/260` -> `260/260`)**, printing its version (`exit_code=0`, `crt_exit`) and **solving a real linear program (`model.lp`) to optimality** (`Objective = 7`, `x = 1`, `y = 3`, wrote `sol.txt`, `268` B, `9,650` HLE calls, `hle_errors=0`).
- `fubark/cyber` `latest` (`0.4-DEV`, `MIT`, Zig scripting language compiler/VM): **`ntdll.dll!NtProtectVirtualMemory` unlocked `cyber.exe` (`181/182` -> `182/182`)**, printing `Cyber 0.4-DEV build-417-e77634a` and full `help` output (`exit_code=0`, `crt_exit`, `hle_errors=0`).
- `oxigraph/oxigraph` `v0.5.14` (`Apache-2.0`, Rust SPARQL/RDF graph database with RocksDB): **`RPCRT4.dll!UuidToStringA` and `RPCRT4.dll!RpcStringFreeA` unlocked `oxigraph_v0.5.14_x86_64_windows_msvc.exe` (`351/353` -> `353/353`)**, creating a real on-disk RocksDB store (`000004.log`, `000009.sst`..`000013.sst`, `MANIFEST-000005`), querying RDF triples as JSON (`{"s":"http://example.org/al","o":"AnotherLayer"}`, `31,432` HLE calls, `exit_code=0`), and exporting SPARQL results to `score.csv` (`31` B, `s,o | http://example.org/al,42`, `31,513` HLE calls, `exit_code=0`).
- `ocaml/dune` `3.26.0` (`MIT`, OCaml MinGW-GNU build system): **`BaseGetNamedObjectDirectory`, `_vscwprintf`, `_wexecvpe`, `NtDuplicateObject`, `NtRaiseHardError`, and `NtReleaseKeyedEvent` moved `dune.exe` from `354/360` to `360/360` (`unresolved=0`)** and past the initial Win32 `0xC0000002` failure into the OCaml runtime (`1,665` HLE calls, `hle_errors=0`), stopping cleanly at `Failure("inet_addr_of_string")`.
- `aardappel/lobster` `v2026.9` (`Apache-2.0`, C++ programming language & VM): **`KERNEL32.dll!FatalAppExitA` cleared the missing OS import**, firing cleanly (`[FatalAppExitA] Please send T:\lobster.exe.exp.log to the developer!`, `219` HLE calls, `hle_errors=0`).

It live-verifies **18 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause)** official, unmodified Windows x64 open-source releases (**zero overlap with Batches 1-37**, unpacked strictly inside `/tmp/m12_batch38/` in WSL and deleted completely before finishing, never committed) with `exit_code=0` under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C++, Fortran (GCC-14), Zig, Go, Rust MSVC, and Rust MinGW-GNU. Every verified run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `ERGO-Code/HiGHS` `v1.16.1` (`MIT`, C++ linear/MIP optimization solver): **unlocked `259/260` -> `260/260`**, solved LP `model.lp` to `Optimal` (`Objective = 7`, `x = 1`, `y = 3`, wrote `sol.txt` `268` B, `exit_code=0`, `9,650` HLE calls)
2. `fubark/cyber` `latest` (`0.4-DEV`, `MIT`, Zig scripting language VM): **unlocked `181/182` -> `182/182`**, `version` and `help` (`exit_code=0`, `crt_exit`, `70` HLE calls)
3. `oxigraph/oxigraph` `v0.5.14` (`Apache-2.0`, Rust SPARQL/RDF graph DB + RocksDB): **unlocked `351/353` -> `353/353`**, SPARQL JSON query + CSV export `score.csv` (`31` B, `exit_code=0`, `31,513` HLE calls)
4. `fortran-lang/fpm` `v0.14.0` (`MIT`, Fortran GCC-14 package manager): `--version` (`0.14.0, alpha`, `exit_code=0`, `crt_exit`, `197/197` imports, `1,932` HLE calls)
5. `VirusTotal/yara-x` `v1.25.0` (`BSD-3-Clause`, Rust pattern matching engine): compiled `test.yar` to binary `compiled.yrc` (`69,054` B, `35,562` HLE calls) and scanned `payload.txt` matching `find_al` (`exit_code=0`, `29,427` HLE calls)
6. `shenwei356/seqkit` `v2.15.0` (`MIT`, Go bioinformatics FASTA/FASTQ toolkit): `stats -o stats.txt reads.fa` (`138` B) and `seq -t DNA -r -p -o rc.fa reads.fa` (`42` B, exact reverse-complement DNA sequences, `exit_code=0`)
7. `shenwei356/brename` `v2.15.0` (`MIT`, Go batch regex renamer): real on-disk batch rename `old_alpha.txt`/`old_beta.txt` -> `new_alpha.txt`/`new_beta.txt` (`exit_code=0`, `604` HLE calls)
8. `terraform-docs/terraform-docs` `v0.25.1` (`MIT`, Go HCL documentation generator): parsed `tf_mod/main.tf` and generated `tf_mod/tf_readme.md` (`513` B, `exit_code=0`, `1,019` HLE calls)
9. `Canop/dysk` `v3.8.2` (`MIT`, Rust MinGW-GNU filesystem lister): `--version` (`3.8.2`) and `--json` (`[]`, `exit_code=0`, `crt_exit`, `223/223` imports, `1,030` HLE calls)
10. `fermyon/spin` `v4.4.0` (`Apache-2.0`, Rust WebAssembly microservice runtime, `109.6 MB`, `316,728` SEH entries): `--version` (`4.4.0`) and `--help` (`exit_code=0`, `306/306` imports, `6,922` HLE calls)
11. `protomaps/go-pmtiles` `v1.31.2` (`BSD-3-Clause`, Go vector map tile toolkit, `59.0 MB`): `version` (`1.31.2`) and `--help` (`exit_code=0`, `48/48` imports, `1,552` HLE calls)
12. `extism/cli` `v1.6.3` (`BSD-3-Clause`, Go WebAssembly plugin CLI): `--version` (`1.6.3`) and `--help` (`exit_code=0`, `46/46` imports, `533` HLE calls)
13. `shenwei356/taxonkit` `v0.20.0` (`MIT`, Go NCBI taxonomy toolkit): `--help` (`Version: 0.20.0`, `exit_code=0`, `46/46` imports, `447` HLE calls)
14. `infracost/infracost` `v0.10.54` (`Apache-2.0`, Go cloud cost estimator, `111.9 MB`, `737,546` relocs): `--version` (`v0.10.54`) and `--help` (`exit_code=0`, `50/50` imports, `1,880` HLE calls)
15. `tektoncd/cli` `v0.47.1` (`Apache-2.0`, Go Tekton pipelines CLI, `79.4 MB`, `327,312` relocs): `version` (`0.47.1`) and `--help` (`exit_code=0`, `50/50` imports, `1,335` HLE calls)
16. `projectdiscovery/tlsx` `v1.5.0` (`MIT`, Go TLS analysis toolkit): `-version` and `-h` (`exit_code=0`, `48/48` imports, `2,689` HLE calls)
17. `projectdiscovery/katana` `v1.9.0` (`MIT`, Go web crawler): `-version` and `-h` (`exit_code=0`, `50/50` imports, `3,095` HLE calls)
18. `hahwul/dalfox` `v3.4.1` (`MIT`, Go security scanner): `--help` (`Dalfox v3.4.1`, `exit_code=0`, `178/178` imports, `6,173` HLE calls)

Additional analyzed targets (`ocaml/dune`, `aardappel/lobster`, and `colmap/colmap` queued from Entry #879) are recorded under Follow-Up Findings below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch38.rs`)

Implemented **11 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`. Reused existing helpers via minimal `pub(super)` visibility widenings on `cli_batch22_ext::CliBatch22State::is_keyed_event_handle`, `godot_msvcrt_gdi_final::format_printf_with_reader`, and `human_cpp_batch7::format_uuid_rfc4122`:

- **`msvcp140.dll` (1 export):**
  - `?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z` (`basic_istream<char>::get(char*, streamsize)`): reads up to `count - 1` bytes using `msvcp140_ext::{resolve_ios_from_stream, streambuf_sgetc, streambuf_sbumpc}`, leaves `'\n'` unconsumed in the buffer, writes NUL terminator, updates `_Chcount` (`this + 0x08`), and sets `ios_base::eofbit` / `ios_base::failbit` per C++ standard rules.
- **`kernel32.dll` / `kernelbase.dll` (2 exports):**
  - `FatalAppExitA`: logs the bounded ANSI message to stderr and calls `cli_batch7_ext::active_hooks().exit_process(1)` when attached.
  - `BaseGetNamedObjectDirectory`: validates output pointer and writes the sandboxed pseudo-directory handle.
- **`ntdll.dll` (4 exports):**
  - `NtProtectVirtualMemory`: validates process handle, non-null output pointers, address, size, and protect flags; page-aligns base down and size up to 4 KiB boundaries and writes `PAGE_READWRITE` into `*OldProtect`.
  - `NtDuplicateObject`: validates handles and current-process pseudo-handles (`null` or `-1`), copies `SourceHandle` into `*TargetHandle` for same-process sandbox duplication, and returns `NTSTATUS_SUCCESS`.
  - `NtRaiseHardError`: validates `Response` pointer and writes `RESPONSE_OK` (`6`) for `OptionOk` (`0`).
  - `NtReleaseKeyedEvent`: validates handle via `cli_batch22_ext::CliBatch22State::is_keyed_event_handle` and returns `NTSTATUS_SUCCESS`.
- **`rpcrt4.dll` (2 exports):**
  - `UuidToStringA`: formats RFC 4122 UUIDs via `human_cpp_batch7::format_uuid_rfc4122` into a tracked heap-allocated NUL-terminated ANSI buffer.
  - `RpcStringFreeA`: frees the tracked buffer allocated by `UuidToStringA` and clears `*String`.
- **`ucrtbase.dll` / `msvcrt.dll` (2 exports):**
  - `_vscwprintf`: reads UTF-16 format string and counts formatted UTF-16 code units via `godot_msvcrt_gdi_final::format_printf_with_reader`.
  - `_wexecvpe`: sandboxed process-replacement refusal returning `-1` with `ERROR_FILE_NOT_FOUND`.

## Live-Verified Batch 38 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `ERGO-Code/HiGHS` `v1.16.1` (MIT, C++ linear/MIP optimization solver)
- **Unlocked by Batch 38:** `MSVCP140.dll!?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z` moved `highs.exe` from `259/260` to `260/260` (`unresolved=0`).
- `highs.exe --version`: printed `HiGHS version 1.16.1 Githash ae2dc9e` (`exit_code=0`, `crt_exit`, `hle_calls=6,622`, `wall=199.71ms`).
- **Functional LP optimization:** `highs.exe --solution_file sol.txt model.lp` solved `Maximize x + 2y` subject to `x + y <= 4, x <= 2, y <= 3` to `Model status: Optimal`, `Objective 7`, `x = 1`, `y = 3`, writing `sol.txt` (`268` B, SHA-256 `e1c1c97ab5e0e62b360149304540fbdbed33c16ff202218eb646c450025f570b`, `exit_code=0`, `crt_exit`, `hle_calls=9,650`, `wall=210.79ms`).

### 2. `fubark/cyber` `latest` (`0.4-DEV`, MIT, Zig scripting language VM)
- **Unlocked by Batch 38:** `ntdll.dll!NtProtectVirtualMemory` moved `cyber.exe` from `181/182` to `182/182` (`unresolved=0`).
- `cyber.exe version`: printed `Cyber 0.4-DEV build-417-e77634a` (`exit_code=0`, `crt_exit`, `hle_calls=69`, `wall=86.97ms`).
- `cyber.exe help`: printed full CLI usage (`exit_code=0`, `crt_exit`, `hle_calls=70`, `wall=84.96ms`).

### 3. `oxigraph/oxigraph` `v0.5.14` (Apache-2.0, Rust SPARQL/RDF graph database)
- **Unlocked by Batch 38:** `RPCRT4.dll!UuidToStringA` and `RPCRT4.dll!RpcStringFreeA` moved `oxigraph_v0.5.14_x86_64_windows_msvc.exe` from `351/353` to `353/353` (`unresolved=0`).
- `--version` and `--help`: printed `oxigraph 0.5.14` and full CLI commands (`exit_code=0`, `hle_calls=11,995` and `12,528`).
- **Functional RDF/SPARQL RocksDB query:** `load -l oxi_db -f data.nt` populated the persistent RocksDB store (`000004.log`, `000008.log`, `000009.sst`..`000013.sst`, `CURRENT`, `IDENTITY`, `LOCK`, `LOG`, `MANIFEST-000005`, `OPTIONS-000007`; exit timeout noted below). Follow-up `query` invocations exited `0` with `RPCRT4.dll=6`:
  - JSON query: emitted `{"head":{"vars":["s","o"]},"results":{"bindings":[{"s":{"type":"uri","value":"http://example.org/al"},"o":{"type":"literal","value":"AnotherLayer"}}]}}` (`hle_calls=31,432`, `wall=2,479.65ms`).
  - CSV query: wrote `score.csv` (`31` B, `s,o | http://example.org/al,42`, SHA-256 `6bacfd684985c25802ddc524da298eb5cb30c33f4a3ea3945beb656b93236b01`, `hle_calls=31,513`, `wall=2,514.56ms`).

### 4. `fortran-lang/fpm` `v0.14.0` (MIT, Fortran GCC-14 package manager)
- `fpm-0.14.0-windows-x86_64-gcc-14.exe --version`: printed `Version: 0.14.0, alpha` / `Program: fpm(1)` (`exit_code=0`, `crt_exit`, `197/197` imports, `hle_calls=1,932`, `wall=92.56ms`).

### 5. `VirusTotal/yara-x` `v1.25.0` (BSD-3-Clause, Rust pattern matching engine)
- `yr.exe --version`: printed `yara-x-cli 1.25.0` (`exit_code=0`, `125/125` imports, `58,249` SEH entries, `hle_calls=1,018`).
- **Functional rule compile + scan:**
  - `yr.exe compile test.yar -o compiled.yrc`: emitted `compiled.yrc` (`69,054` B, SHA-256 `0d58eba9a727574c3b6a896052540a6a80d9ebac7399e7abe33ce2277393494c`, `exit_code=0`, `hle_calls=35,562`, `wall=712.56ms`).
  - `yr.exe scan test.yar payload.txt`: matched `find_al payload.txt` (`exit_code=0`, `hle_calls=50,497`, `wall=821.04ms`).
  - `yr.exe scan -C compiled.yrc payload.txt`: matched `find_al payload.txt` from the compiled binary rule (`exit_code=0`, `hle_calls=29,427`, `wall=757.14ms`).

### 6. `shenwei356/seqkit` `v2.15.0` (MIT, Go bioinformatics FASTA/FASTQ toolkit)
- `seqkit.exe version`: printed `seqkit v2.15.0` (`exit_code=0`, `48/48` imports, `hle_calls=1,771`).
- **Functional FASTA stats + reverse-complement:**
  - `seqkit.exe stats -o stats.txt reads.fa`: wrote `stats.txt` (`138` B, SHA-256 `4233550c038c2fa0a7dfc0d04abcf9dd534a87c6e9a4c1ca77c8b55230b122ff`, `num_seqs=2`, `sum_len=28`, `min_len=12`, `avg_len=14`, `max_len=16`, `exit_code=0`, `hle_calls=2,534`, `wall=307.70ms`).
  - `seqkit.exe seq -t DNA -r -p -o rc.fa reads.fa`: wrote `rc.fa` (`42` B, SHA-256 `51d581101e3a0a5c1fddcea17c028994982fdc4e4652bf40225e8f9e1fb5d894`, `>seq1 TTACGTACGCAT`, `>seq2 AAAATTTTGGGGCCCC`, `exit_code=0`, `hle_calls=2,390`, `wall=268.56ms`).

### 7. `shenwei356/brename` `v2.15.0` (MIT, Go batch regex renamer)
- **Functional batch rename:** `brename.exe -p ^old_ -r new_ br_test` renamed `old_alpha.txt` -> `new_alpha.txt` and `old_beta.txt` -> `new_beta.txt` on disk (`exit_code=0`, `48/48` imports, `hle_calls=604`, `wall=163.92ms`).

### 8. `terraform-docs/terraform-docs` `v0.25.1` (MIT, Go HCL doc generator)
- `--version`: printed `terraform-docs version v0.25.1 d73141f windows/amd64` (`exit_code=0`, `48/48` imports, `hle_calls=647`).
- **Functional HCL parsing + Markdown output:** `terraform-docs.exe markdown table --output-file tf_readme.md tf_mod` wrote `tf_mod/tf_readme.md` (`513` B, SHA-256 `b2302cd6fbc7127bb8bd5c1506310e8da74f5560598a1f80906440030d8cf579`, `exit_code=0`, `hle_calls=1,019`, `wall=343.90ms`).

### 9-18. Additional Verified Batch 38 Tools (`exit_code=0`, `unresolved=0`, `hle_errors=0`)
- `Canop/dysk` `v3.8.2` (`MIT`, Rust MinGW-GNU): `--version` and `--json` (`[]`, `exit_code=0`, `crt_exit`, `hle_calls=1,030`, `wall=125.75ms`).
- `fermyon/spin` `v4.4.0` (`Apache-2.0`, Rust WASM runtime): `--version` and `--help` (`exit_code=0`, `306/306` imports, `316,728` SEH entries, `hle_calls=6,922`).
- `protomaps/go-pmtiles` `v1.31.2` (`BSD-3-Clause`, Go map tiles): `version` and `--help` (`exit_code=0`, `48/48` imports, `264,592` relocs, `hle_calls=1,552`).
- `extism/cli` `v1.6.3` (`BSD-3-Clause`, Go WASM plugins): `--version` and `--help` (`exit_code=0`, `46/46` imports, `hle_calls=533`).
- `shenwei356/taxonkit` `v0.20.0` (`MIT`, Go taxonomy): `--help` (`exit_code=0`, `46/46` imports, `hle_calls=447`).
- `infracost/infracost` `v0.10.54` (`Apache-2.0`, Go cloud cost): `--version` and `--help` (`exit_code=0`, `50/50` imports, `737,546` relocs, `hle_calls=1,880`).
- `tektoncd/cli` `v0.47.1` (`Apache-2.0`, Go CI CLI): `version` and `--help` (`exit_code=0`, `50/50` imports, `327,312` relocs, `hle_calls=1,335`).
- `projectdiscovery/tlsx` `v1.5.0` (`MIT`, Go TLS): `-version` and `-h` (`exit_code=0`, `48/48` imports, `hle_calls=2,689`).
- `projectdiscovery/katana` `v1.9.0` (`MIT`, Go crawler): `-version` and `-h` (`exit_code=0`, `50/50` imports, `hle_calls=3,095`).
- `hahwul/dalfox` `v3.4.1` (`MIT`, Go scanner): `--help` (`exit_code=0`, `178/178` imports, `hle_calls=6,173`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`ocaml/dune` `3.26.0`:** Batch 38 resolved all 6 missing imports (`354/360` -> `360/360`) and cleared the initial `Win32 error 0xC0000002`, advancing to `1,665` HLE calls (`hle_errors=0`) before OCaml's `Unix` init raised `Failure("inet_addr_of_string")` after 4 `ws2_32.dll` calls. Needs focused inspection of which `ws2_32.dll` call OCaml invokes during startup.
2. **`oxigraph/oxigraph` `v0.5.14` `load` exit wait:** `oxigraph load -l oxi_db -f data.nt` successfully built the entire RocksDB database on disk (confirmed by subsequent `query` runs returning exact JSON and CSV results with `exit_code=0`), then timed out at 15s-25s during RocksDB flush/shutdown.
3. **`fubark/cyber` `0.4-DEV` script loading:** `version` and `help` exit `0` at `182/182` imports, while `cyber.exe fib.cy` reported `CompileError: Resolve module fib.cy, error: Unexpected` after 100 HLE calls (worth inspecting which `kernel32` file-path/stat call Cyber's Zig module resolver expects).
4. **`aardappel/lobster` `v2026.9`:** `FatalAppExitA` cleared the missing OS import and fired cleanly; `lobster.exe` still has 19 unresolved non-OS symbols (likely SDL/OpenGL/dynamic imports) and invoked `FatalAppExitA` on `-v`/`--help`/`hello.lobster`.
5. **`colmap/colmap` `4.2.1` (queued from Entry #879):** Full DLL graph scan showed `colmap.exe` itself still misses 5 `VCOMP140.DLL` OpenMP exports alongside `AUTHZ.dll` (`6` in `Qt6Core.dll`), `DNSAPI.dll` (`3` in `Qt6Network.dll`), `WINSPOOL.DRV` (`2` in `Qt6PrintSupport.dll`), `boost_serialization` `codecvt` methods, `boost_random` `CryptEnumProvidersA`, `OpenImageIO_Util` `_stricmp_l`/`_strnicmp_l`, `dbus-1-3` `_mbsnicmp`, and `libwinpthread-1` `isleadbyte`. Kept out of Batch 38 to avoid unverified stubs without live COLMAP startup.
6. **`ERGO-Code/HiGHS` `v1.16.1` `--help`:** `--version` and LP solving exited `0` (`crt_exit`), while `--help` threw CLI11's `CallForHelp` C++ exception (`0xE06D7363`), matching Entry #872 `micromamba`.
7. **`shenwei356/seqkit` `v2.15.0` stdout close:** Writing to files (`-o stats.txt`, `-o rc.fa`) exits `0`, whereas writing to stdout prints the exact result before hitting Go's `close /dev/stdout: Win32 error 0x000005B4` (same pattern as `trdsql` in Entry #872).
8. **`fortran-lang/fpm` `v0.14.0` `new`:** `--version` exits `0`, while `fpm new` tries to spawn `cmd /d /c ...`, which is absent on the sandboxed Linux `PATH`.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch38/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `brename_windows_amd64.exe.tar.gz` | 4,028,876 | `6fc5dd10bf9f1f67072e4b0dd577ff56a643c95f45692a70d1f638bcd09f7e6e` | MIT |
| `colmap-x64-windows-nocuda.zip` | 127,731,595 | `c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae` | BSD-3-Clause |
| `cyber-windows-x64.zip` | 1,198,808 | `367a5df9136671108ed30cb5f8c06086b05856f6719317659835a9d7bde7a627` | MIT |
| `dalfox-v3.4.1-windows-x86_64.zip` | 10,704,202 | `a53d75dfa4b9483e14ed9f885a40fc3288b5bd443aa9cf477431224a7c678548` | MIT |
| `dune-3.26.0-x86_64-pc-windows-gnu.zip` | 7,173,699 | `a83535179209dce2c6fa107015b2ceec57a7afe93eee4d5f5397814d2bf0cd79` | MIT |
| `dysk-v3.8.2-x86_64-pc-windows-gnu.zip` | 1,789,083 | `4ad33528a87d7127546f8d84ec07a12d1d6b5109286bc168ddbad2646ca3a73e` | MIT |
| `extism-v1.6.3-windows-amd64.zip` | 6,145,895 | `47e4ed2782445b2b08a4d1ac127211588f8b4d1fc25fd6481d4cb65151b5213c` | BSD-3-Clause |
| `fpm-0.14.0-windows-x86_64-gcc-14.exe` | 7,703,331 | `d6028f732093e64fc8d16939ed5d9ec71adf25ea89a74dfe2540238366f3769e` | MIT |
| `highs-1.16.1-x86_64-windows-static-mit.zip` | 19,472,257 | `74421b1adf3a35d26cbd9a9754f0c69070d1ef59103738edb010bb085c29a587` | MIT |
| `infracost-windows-amd64.zip` | 32,762,767 | `59bb8d4928f9a5a6803482f8c5d4df18520e52e33c4fdfe87c9e0333dbc16c38` | Apache-2.0 |
| `katana_1.9.0_windows_amd64.zip` | 16,664,976 | `9e74ba15955c6dcff1548d027f0b2bbad9addffba2c6817cc2a237754d6e62bd` | MIT |
| `lobster_windows_release.zip` | 15,023,715 | `4d01ee653765fc70d257479caa5abeca7f4dbeda2af4a72598141754baf2b13b` | Apache-2.0 |
| `oxigraph_v0.5.14_x86_64_windows_msvc.exe` | 13,924,352 | `c77e500efeda2382aae657f5893f6ab095afe5d6087a299ee31512ca0094d488` | Apache-2.0 |
| `go-pmtiles_1.31.2_Windows_x86_64.zip` | 17,842,310 | `a658baa4d7e55020aef6ca17bd9ff9faa1582671266b36f58c52db0ac8e785a1` | BSD-3-Clause |
| `seqkit_windows_amd64.exe.tar.gz` | 9,408,851 | `50198b6f1e50158f34f7437c1c18920e2c2d3ccb785da84594cbebcf0dfbbfd6` | MIT |
| `spin-v4.4.0-windows-amd64.zip` | 35,644,673 | `88bbaef1d74cdc0829c116746b316201149bf815e45b942d7bd87027aaf26db4` | Apache-2.0 |
| `taxonkit_windows_amd64.exe.tar.gz` | 4,474,470 | `8606581e4ab19d061faa5dc93f267fba96cb3929bd20caba4be8ff714fa73a1e` | MIT |
| `terraform-docs-v0.25.1-windows-amd64.zip` | 7,674,781 | `b9d1ceaf9136fcf4ddce55a5590cc4fca19ac349542c51c28b8dfa642ed85fa8` | MIT |
| `tkn_0.47.1_Windows_x86_64.zip` | 22,811,098 | `60ef0882223171695b06af7c08a0484296e4d739c7abf52686129c9d51dca66b` | Apache-2.0 |
| `tlsx_1.5.0_windows_amd64.zip` | 11,208,808 | `68cc3795d14e6c7eaf9b7e4f3355afd514790774bdb667a0cf75286a0adc66c8` | MIT |
| `yara-x-v1.25.0-x86_64-pc-windows-msvc.zip` | 9,150,304 | `9798c3bcb81652df005f00b9b72e92732c998e925a2973dbd2558ad6f5ccc0ea` | BSD-3-Clause |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/colmap/bin/colmap.exe` (`18,253,824` B): `cca7acf7618703b5766e456f1b27940bd4a63ee904960bba78c8ea92a35121dd`
- `bin/highs/bin/highs.exe` (`6,267,392` B): `38a73914b4e87fa1af928536dd68f2446edde02dcd161606eb97b8fef5be42e9`
- `bin/lobster/bin/lobster.exe` (`9,266,176` B): `b158e61f78032639f5d6eecaf4c5bd43273d1619400e888531ccc3b1779ffd21`
- `bin/fpm/fpm-0.14.0-windows-x86_64-gcc-14.exe` (`7,703,331` B): `d6028f732093e64fc8d16939ed5d9ec71adf25ea89a74dfe2540238366f3769e`
- `bin/cyber/cyber.exe` (`3,460,096` B): `fd80159b264bed64d62b594bf54af3ee727ee1c3cc9c81f59aa805974bacf436`
- `bin/dune/dune-3.26.0-x86_64-pc-windows-gnu/dune.exe` (`23,773,415` B): `b4d1951d3a473c9b624ecb680f53f425427cf2db74071f2fa51107edae3a95c7`
- `bin/yara_x/yr.exe` (`26,648,064` B): `0bcbc58048bef61b7a6a37602d68fdf2d23780bc1cf35abc25aaa3e4678979ec`
- `bin/oxigraph/oxigraph_v0.5.14_x86_64_windows_msvc.exe` (`13,924,352` B): `c77e500efeda2382aae657f5893f6ab095afe5d6087a299ee31512ca0094d488`
- `bin/dysk/dysk-v3.8.2-x86_64-pc-windows-gnu/dysk.exe` (`4,269,056` B): `c4be212bf24a06fec15b0433b8203ae74d594138a2332c486b4fc069b1e9ba03`
- `bin/spin/spin.exe` (`109,623,296` B): `80a5a1cc3f922252539e2d23e590cc4963165df81e68ee4fd5c4cf6f08f82ee1`
- `bin/seqkit/seqkit.exe` (`21,845,504` B): `1e292106259337c4d76e381813bea03fb8223b07367bbffe1753aa5a8a0daa4b`
- `bin/pmtiles/pmtiles.exe` (`58,970,112` B): `5d6fe5b31e5626fe894c150456558100faa0ff6b6346af7a3158d503741d13db`
- `bin/extism/extism.exe` (`16,755,712` B): `4c5c64c1e8f88eccc09c47cf24aa543d5242a5e96ca95cfb2ef54a6b9676da2b`
- `bin/taxonkit/taxonkit.exe` (`11,201,024` B): `ea28a7e4cc47ac16ccd9e98d93c3465b374f33d21e79c4c6fa2c7767a0f15cdc`
- `bin/brename/brename.exe` (`9,912,320` B): `c8d5f3fa5b6e6a7846159032553dc26c5e7933c81261ce29c8f0fe71ef26ed81`
- `bin/terraform_docs/terraform-docs.exe` (`19,768,832` B): `9a288f46e6abdc4e7712a7ca0d807a930a2cc7adfa763ea5ade5c94d0d96d49d`
- `bin/infracost/infracost.exe` (`111,929,856` B): `51822d645d42b21f0e8214a8cbb26886714aedec358b37f7f743656bfd47dc49`
- `bin/tkn/tkn.exe` (`79,416,320` B): `073e37fe8328e8938c83e608e409d7ea2312c9d96396a48658f55204b5f322a8`
- `bin/tlsx/tlsx.exe` (`32,634,880` B): `097caa54881f0db8b49724c415d30d66d83e132c1b7d903b2447692f798726c5`
- `bin/katana/katana.exe` (`49,512,448` B): `8b3d145db473a3a24f1559c2f25cb8415aa9930e516cee1d9ee81a9fac3eb05d`
- `bin/dalfox/dalfox-v3.4.1-windows-x86_64/dalfox.exe` (`29,318,656` B): `568782986f5cbe2c36a3ca78ce002a9f4a761c213a8df1866761b41a18fc9709`
- `work/sol.txt` (`268` B): `e1c1c97ab5e0e62b360149304540fbdbed33c16ff202218eb646c450025f570b`
- `work/score.csv` (`31` B): `6bacfd684985c25802ddc524da298eb5cb30c33f4a3ea3945beb656b93236b01`
- `work/compiled.yrc` (`69,054` B): `0d58eba9a727574c3b6a896052540a6a80d9ebac7399e7abe33ce2277393494c`
- `work/stats.txt` (`138` B): `4233550c038c2fa0a7dfc0d04abcf9dd534a87c6e9a4c1ca77c8b55230b122ff`
- `work/rc.fa` (`42` B): `51d581101e3a0a5c1fddcea17c028994982fdc4e4652bf40225e8f9e1fb5d894`
- `work/tf_mod/tf_readme.md` (`513` B): `b2302cd6fbc7127bb8bd5c1506310e8da74f5560598a1f80906440030d8cf579`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `19.43s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch38`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 26s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch38`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-884`: `PASS` (`2062` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-884`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/m12_batch38` removed inside WSL and verified absent (`CLEANUP_OK`).
