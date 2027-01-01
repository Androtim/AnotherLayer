# Entry #960: M12 Batch 62 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry960-m12-batch62`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **4 new documented `vcomp140.dll` OpenMP exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch62.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`) and fixes a **real `SIGSEGV` crash** in `crates/al-runtime/src/linux64_exec.rs` (`run_all_tls_thread_detach` invoking a dynamically loaded DLL's `DLL_THREAD_DETACH` TLS callback on worker threads whose `TEB->ThreadLocalStoragePointer[tls_index]` slot was never allocated because the DLL loaded after the worker started).

It live-verifies **8 strictly permissive (`MIT` / `Apache-2.0`)** official, unmodified Windows x64 open-source releases (across C++ MSVC + OpenMP, C++ MSVC binary instrumentation, Zig, Go, and Go + embedded Rust cdylib; zero overlap with Batches 1-61 across all prior devlog entries, unpacked strictly inside `/tmp/al-m12-batch62/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `IlyaGrebnov/libbsc` `v3.4.1` (`Apache-2.0`, C++ MSVC + OpenMP block-sorting data compressor):
   - **Unlocked `bsc.exe`** from `133/137` (`97.1%`, 4 unresolved `VCOMP140.DLL` OpenMP imports) to **`137/137` (`100.0%`, `unresolved=0`)**.
   - Banner (no args): printed full `bsc` usage options (`740` HLE calls, `VCOMP140.DLL=1`, `hle_errors=0`, `exit_code=1`, `crt_exit`, `64.92ms`).
   - `e bsc_input.txt bsc_archive.bsc -b1 -e2 -t` (single-block sequential): encoded `65,000` B to `470` B in `0.004s` (`16.67 MB/s`; `736` HLE calls, `VCOMP140.DLL=11`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `66.37ms`).
   - `d bsc_archive.bsc bsc_output.txt -t`: decoded `470` B back to `65,000` B in `0.002s` (`40.11 MB/s`; `738` HLE calls, `VCOMP140.DLL=7`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `59.23ms`).
   - Byte-exact SHA-256 roundtrip match: `ca0830545740555d9c7b3c3f24364c14f5055c639f91e1421fa0c7fdfce65ddc` (`MATCH=True`).
   - Default OpenMP parallel mode (without `-t`): `e bsc_input.txt bsc_omp.bsc -b1 -e2` and `d bsc_omp.bsc bsc_omp.txt` both exited `0` (`VCOMP140.DLL=10` / `VCOMP140.DLL=4`) with identical SHA-256 (`MATCH=True`).
2. `kcl-lang/cli` `v0.13.3` (`Apache-2.0`, Go + embedded Rust cdylib KCL configuration compiler, `142.7 MB`):
   - **Fixed real `SIGSEGV` (`rc=-11`)** during worker thread teardown after `kcl.exe run hello.k` compiled and printed output. Verified via `gdb` that an exiting `al-guest-worker` thread ran the dynamically loaded Rust DLL's `DLL_THREAD_DETACH` TLS callback while `TEB->ThreadLocalStoragePointer[0]` was `0x0`, dereferencing `0x148(%rax)`.
   - `--version`: printed `kcl version 0.13.3-windows-amd64` (`48/48`, `unresolved=0`, `361,880` relocs, `86,391` SEH entries, `1,766` HLE calls, `dyn_load=8`, `dyn_proc=30`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `973.48ms`).
   - `--help`: printed full CLI reference (`1,612` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `833.26ms`).
   - `run hello.k` (3 consecutive runs after fix): compiled `hello.k` and printed `name: AnotherLayer`, `batch: 62`, `sum: 42`, exiting `0` (`ExitProcess`) on all 3 runs (`37,151` / `36,956` / `37,413` HLE calls, `VCRUNTIME140.dll=8,475-8,480`, `dyn_load=10`, `dyn_proc=42`, `hle_errors=0`, `1170.07ms-1323.63ms`).
3. `kristoff-it/ziggy` `v0.3.0` (`MIT`, Zig data serialization language & LSP):
   - `version`: printed `0.3.0` (`63/63`, `unresolved=0`, `1,020` relocs, `1,142` SEH entries, `76` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `51.25ms`).
   - `--help`: printed full command reference (`74` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `55.85ms`).
   - `fmt ztest.ziggy`: formatted single-line `.name = "AnotherLayer", .batch = 62, .enabled = true` into canonical multi-line Ziggy (`exit_code=0`).
   - `fmt --check ztest.ziggy`: verified formatted file passes check (`exit_code=0`, `ExitProcess`).
4. `lief-project/LIEF` `1.0.0` (`Apache-2.0`, C++ MSVC PE/ELF/Mach-O binary instrumentation toolkit, 24 `.exe` tools):
   - `pe_reader.exe ziggy.exe`: parsed real PE64 headers, sections, imports, IAT/ILT, TLS, relocations, overlay, CodeView debug GUID (`ziggy.pdb`), and REPRO entry (`101/101`, `unresolved=0`, `19,514` relocs, `2,517` SEH entries, `10,930` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `111.10ms`).
   - `abstract_reader.exe ziggy.exe`: parsed `ziggy.exe` through LIEF's abstract binary interface (`101/101`, `unresolved=0`, `22,884` relocs, `3,464` SEH entries, `9,761` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `135.24ms`).
   - `elf_reader.exe /tmp/al-m12-batch62/true_elf` (copy of `/bin/true`): parsed real Linux ELF64 notes, GNU ABI tag, and `.eh_frame` (`96/96`, `unresolved=0`, `6,002` relocs, `1,935` SEH entries, `7,605` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `75.41ms`).
   - `pe_authenticode_check.exe ziggy.exe`: verified unsigned PE64 and printed `Signature failed!` (`101/101`, `unresolved=0`, `4,044` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `69.71ms`).
5. `StyraInc/regal` `v0.45.0` (`Apache-2.0`, Go Rego linter & language server, `40.9 MB`):
   - `version`: printed `Version: 0.45.0`, `Go Version: go1.27.0`, `OPA Version: 1.23.3`, platform, commit, and timestamp (`51/51`, `unresolved=0`, `137,190` relocs, `25,706` SEH entries, `7,233` HLE calls, `dyn_load=13`, `dyn_proc=36`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `540.10ms`).
   - `lint policy.rego`: parsed and flagged `directory-package-mismatch` (`1 file linted. 1 violation found.`; `10,164` HLE calls, `hle_errors=0`, `exit_code=3`, `ExitProcess`, `627.86ms`).
   - `lint authz/policy.rego`: parsed clean policy and printed `1 file linted. No violations found.` (`10,631` HLE calls, `dyn_load=13`, `dyn_proc=37`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `620.74ms`).
6. `AlexxIT/go2rtc` `v1.11.0` (`MIT`, Go WebRTC/RTSP/RTMP/HLS media streaming server, `21.2 MB`):
   - `-v`: printed `go2rtc version 1.11.0 (085d6ab) windows/amd64` (`48/48`, `unresolved=0`, `99,682` relocs, `18,835` SEH entries, `383` HLE calls, `dyn_load=10`, `dyn_proc=16`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `242.44ms`).
   - `-h`: printed full CLI flags (`340` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `235.37ms`).
7. `apernet/hysteria` `app/v2.14.1` (`MIT`, Go QUIC proxy/tunnel, `25.8 MB`):
   - `version`: printed banner, `Version: v2.14.1`, toolchain, commit, and `quic-go` version (`48/48`, `unresolved=0`, `124,356` relocs, `22,844` SEH entries, `467` HLE calls, `dyn_load=9`, `dyn_proc=22`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `279.37ms`).
   - `--help`, `client --help`, `server --help`: printed full CLI references (`527` / `484` / `451` HLE calls, `hle_errors=0`, all `exit_code=0`, `ExitProcess`, `256.79ms-277.44ms`).
8. `danvergara/dblab` `v0.57.0` (`MIT`, Go interactive database CLI/TUI, `42.0 MB`):
   - `--version`: printed `dblab version v0.57.0` (`48/48`, `unresolved=0`, `99,366` relocs, `21,768` SEH entries, `1,425` HLE calls, `dyn_load=14`, `dyn_proc=35`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `338.36ms`).
   - `--help`: printed full CLI flags (`1,360` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `411.23ms`).

## New Win64 Exports and Root-Cause Fix

Implemented **4 unique new exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch62.rs` (pure Rust `std`, zero external crates, zero host escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`vcomp140.dll` (4):** `_vcomp_ordered_begin`, `_vcomp_ordered_end`, `_vcomp_ordered_loop_end`, `omp_set_dynamic`. Matches AnotherLayer's single-threaded `vcomp140.dll` team model (alongside batches 6, 10, 24, 34, 52, and 56): ordered regions execute sequentially in order, and `omp_set_dynamic` records the requested flag while `omp_get_dynamic()` continues to report `0` (permitted by OpenMP).

### Root-Cause Bug Fix (`crates/al-runtime/src/linux64_exec.rs`)

- **`run_all_tls_thread_detach` NULL static TLS slot dereference (`kcl.exe` `SIGSEGV`):** When a Go or native process spawns worker threads (`al-guest-worker`) before dynamically loading a DLL with static TLS via `LoadLibraryW`, the earlier worker threads never ran `install_dll_tls_slot_for_current_thread` (or `DLL_THREAD_ATTACH`) for that DLL. On worker thread exit, `run_all_tls_thread_detach()` iterated the live `dll_tls_templates` list and invoked the DLL's `DLL_THREAD_DETACH` callback with `TEB->ThreadLocalStoragePointer[tls_index] == 0`, causing a NULL pointer dereference in `kcl.exe`'s embedded Rust DLL (`cmpq $0x0, 0x148(%rax)`). Added `dll_tls_slot_is_installed(tls_index, tls_array_ptr)` and skipped `DLL_THREAD_DETACH` callbacks for DLLs whose static TLS slot is not allocated on the exiting thread, backed by unit test `dll_tls_thread_detach_skips_uninstalled_slots`.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al-m12-batch62/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `bsc-3.4.1-x64.zip` | 1,848,243 | `c46b9f22d54ca1ced98a4b838b18ce61cf84fa5c1f5ecc9c1d678358ff5e4fe9` | Apache-2.0 |
| `ziggy-x86_64-windows.zip` | 557,198 | `93e5a498eddbe7dff4d874f83c63567180c59ddba3f764dd76bce51ca191d0c5` | MIT |
| `go2rtc_win64.zip` | 8,295,611 | `581e7d4974df534c6412bde40b60feca5ac26f38a0491b5be879e8b680626668` | MIT |
| `regal.exe` | 40,944,128 | `1021572199874f36e1d2aa4d2f2d52eab2dbab398430bac73bb85a6b06cff1d6` | Apache-2.0 |
| `hysteria.exe` | 25,834,496 | `e7548e893a8af8e50126595795641201433ba820907ba63e8fd931899b39b84a` | MIT |
| `kcl-v0.13.3-windows-amd64.zip` | 59,474,805 | `a88be63f2e18ca75423436d9ab6ad0bfe3f6f10708b646230976c2b677d55892` | Apache-2.0 |
| `dblab_0.57.0_windows_amd64.tar.gz` | 13,339,913 | `72c459e97f49038278f75655a43a2fb08f6d8337e8559d972e7bcf361847b683` | MIT |
| `LIEF-1.0.0-win64.zip` | 40,231,898 | `1ad0799a5e699505f7e4ad31fd196105867cf29fd8b74485f32d02cfaba94fe2` | Apache-2.0 |

### Extracted Key PE64 Binaries

- `libbsc/bsc.exe` (`6,235,136` B): `88bd39d0b05478c348479adc07d499b4e43e61d4988799dee441f0e663e92f7c`
- `ziggy/ziggy.exe` (`1,525,248` B): `3a0596ac7de1d8bd29705266c4a3b90399c279bc1cb44aa6dbf311a8b2b4116a`
- `go2rtc/go2rtc_windows_amd64.exe` (`21,180,928` B): `f2a9ab0f10f6e2fc998e320fda15d01edf5b3c66a5f834371e683c1d9bc899ba`
- `regal/regal.exe` (`40,944,128` B): `1021572199874f36e1d2aa4d2f2d52eab2dbab398430bac73bb85a6b06cff1d6`
- `hysteria/hysteria.exe` (`25,834,496` B): `e7548e893a8af8e50126595795641201433ba820907ba63e8fd931899b39b84a`
- `kcl/kcl.exe` (`142,662,656` B): `eb7ad1eb5c3ee3ca512100b07f5c5668ab0960b6787955dc3bd87aa4a1db0cc3`
- `dblab/dblab.exe` (`41,980,416` B): `ddef56eb253f0d330380adf9185af9c1a96f8965f6699e564c14873dcabe9278`
- `lief/LIEF-1.0.0-win64/bin/pe_reader.exe` (`2,193,408` B): `581a33eafda55f7d35c617f192ffb53450239d421caf6e6679247e7477096613`
- `lief/LIEF-1.0.0-win64/bin/abstract_reader.exe` (`3,021,824` B): `69380d4c6c3200bfbc0dd3860a9e287311275176ddfbb17c1fb9bc5a2d9f2730`
- `lief/LIEF-1.0.0-win64/bin/disassembler.exe` (`3,017,728` B): `5d8507d7d2068ab8499fafb55dec18c9501ee4b0bced5755482d85184d8ab361`
- `lief/LIEF-1.0.0-win64/bin/elf_reader.exe` (`1,266,176` B): `44e1904b884b93a9b509c6eded6ff57c837c6732c0a81f94677f6c4486be64c3`
- `lief/LIEF-1.0.0-win64/bin/pe_authenticode_check.exe` (`2,185,728` B): `603dac370ed58b54932156cfa178f66e7befb3baf22d1c4f1f904cdb81bdeb3f`
- `lief/LIEF-1.0.0-win64/bin/pdb_inspect.exe` (`496,128` B): `13f90390a49aec51579b0564473cfe5ae02bbdd823e9ca7ee06bdaa5c00ed8ee`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 09s`).
  - `cargo test -p al-hle --lib -j 3`: passed (`1404 passed; 0 failed; 1 ignored; 11.88s`).
  - `cargo test -p al-runtime --lib -j 3`: passed (`291 passed; 0 failed; 2 ignored; 16.66s`).
  - `cargo test -p al-hle --tests -j 3`: passed (`46` suites including `--lib`: `1675 passed; 0 failed; 1 ignored`, i.e., `271` integration tests).
  - `cargo test -p al-runtime --tests -j 3`: passed (`20` suites including `--lib`: `360 passed; 0 failed; 2 ignored`, i.e., `69` integration tests).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`1m 10s`).
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2391` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (verified after creating this file).
- Cleanup:
  - `/tmp/al-m12-batch62` removed inside WSL and verified absent.
  - `Cargo.lock` unchanged (`0` external crates).
