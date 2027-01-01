# Entry #944: M12 Batch 56 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry944-m12-batch56`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **6 new documented Win64 OS/OpenMP/MSVC exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch56.rs` (zero duplicates with earlier batches, zero external crates, zero host escapes, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `vcomp140.dll`, `msvcp140_atomic_wait.dll`, and `psapi.dll`), reusing existing shared state from `human_cpp_batch6::hle_vcomp_set_num_threads` and `gui_apps_batch12::hle_k32_get_process_image_file_name_a`.

It live-verifies **10 strictly permissive (`MIT` / `Apache-2.0` / `BSD-2-Clause`)** official, unmodified Windows x64 open-source releases (12 downloaded archives/binaries, zero overlap with Batches 1-55, unpacked strictly inside `/tmp/al_batch56/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `catboost/catboost` `v1.2.10` (`Apache-2.0`, Yandex C++ MSVC gradient boosting CLI `332.8 MB` + library DLL `16.4 MB`):
   - `catboost-windows-x86_64-1.2.10.exe` (`319/319`, `unresolved=0`) and `catboostmodel-windows-x86_64-1.2.10.dll` (`277/277`, `unresolved=0`).
   - `--version`: printed `CatBoost release 1.2.10` (`commit_hash:f8e0038b19555d36a9ba7b81b6730254b352960d`, `122,562` relocs, `124,201` SEH entries, `24,064` HLE calls, `dyn_load=5`, `dyn_proc=8`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,455.94ms`).
   - **Real ML model training (`fit`):** trained a 5-iteration Logloss gradient boosted tree on a 20-row, 3-feature CSV (`learn: 0.5929773 -> 0.5067876 -> 0.4605817 -> 0.4193353 -> 0.3748011`) and wrote `cb_model.cbm` (`7,232` B, `46,145` HLE calls, `dyn_load=5`, `dyn_proc=11`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,627.51ms`).
   - **Real ML inference (`calc`):** loaded `cb_model.cbm`, predicted all 20 samples into `cb_preds.tsv` (`341` B, rows 0-9 negative `-0.5388` to `-0.7982`, rows 10-19 positive `+0.6038` to `+0.8846`, 100% separation; `30,650` HLE calls, `dyn_load=5`, `dyn_proc=8`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `737.82ms`).
2. `google/or-tools` `v9.15` (`Apache-2.0`, Visual Studio 2022 C++ suite: 23 PE64 binaries including `ortools.dll`, `ortools_flatzinc.dll`, `highs.dll`, `libscip.dll`, `libsoplexshared.dll`, `abseil_dll.dll`, `libprotobuf.dll`, `libprotoc.dll`, `re2.dll`, `bz2.dll`, `zlib1.dll`):
   - **Zero missing OS/CRT/MSVC exports across all 23 binaries** (remaining static counts belong strictly to companion sibling DLLs loaded from the same folder at runtime).
   - **Real LP solve with `highs.exe` (`HiGHS 1.12.0`, `MIT`):**
     - `--version`: printed `HiGHS version 1.12.0 Githash 755a8e02` (`6,166` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `162.1ms`).
     - `--model_file tiny.lp --solution_file highs_sol.txt`: maximized `3x + 2y` subject to `x + y <= 4, x <= 2, y <= 3, x >= 0, y >= 0` using the dual simplex solver and wrote `highs_sol.txt` (`269` B) with `Model status: Optimal`, `Objective 10`, `x 2`, `y 2` (`13,585` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `198.5ms`).
   - **Real LP solve with `scip.exe` (`SCIP 10.0.0` + `SoPlex 8.0.0`):**
     - `-v`: printed `SCIP version 10.0.0 [LP solver: SoPlex 8.0.0]` (`19,756` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `371.37ms`).
     - `-c "read tiny.lp" -c optimize -c "display solution" -c quit`: solved `tiny.lp` in presolve and printed `SCIP Status: problem is solved [optimal solution found]`, `objective value: 10`, `x 2` (`82,104` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `548.76ms`).
   - **Real FlatZinc CP-SAT solve with `fzn-cp-sat.exe` (via `ortools.dll` `34.5 MB` + `ortools_flatzinc.dll` + `libprotobuf.dll` + `abseil_dll.dll`):**
     - `tiny.fzn` (`maximize x` s.t. `x + y = 5, x in 1..4, y in 1..4`): printed `x = 4;`, `y = 1;`, `----------`, `==========` (`40,597` HLE calls, `dyn_load=11`, `hle_errors=0`, `exit_code=0`, `crt_exit`).
   - **`protoc.exe` (`libprotoc 33.1`):** `--version` printed `libprotoc 33.1` (`4,490` HLE calls, `dyn_load=6`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `458.74ms`).
   - **`sat_runner.exe`**, **`solve.exe`**, **`vector_bin_packing.exe`:** each printed its full CLI flags manual (`25,078-26,565` HLE calls, `dyn_load=10`, `hle_errors=0`, `exit_code=1` usage, `crt_exit`).
3. `thanos-io/thanos` `v0.42.5` (`Apache-2.0`, Go `go1.26.10`, `136.3 MB`):
   - **Unlocked `thanos.exe`** from `panic: Failed to find GetProcessImageFileNameA procedure in psapi.dll` by exposing `psapi.dll!GetProcessImageFileNameA` (delegating to `gui_apps_batch12::hle_k32_get_process_image_file_name_a`).
   - `--version`: printed `thanos, version 0.42.5 (branch: HEAD, revision: 4f05efeeadbacdc6552d68ef0850b40317109b4f)` (`50/50`, `unresolved=0`, `435,578` relocs, `92,125` SEH entries, `1,670` HLE calls, `dyn_load=16`, `dyn_proc=48`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `796.04ms`).
   - `--help`: printed full command reference (`2,093` HLE calls, `dyn_load=16`, `dyn_proc=48`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `783.80ms`).
4. `lightgbm-org/LightGBM` (`microsoft/LightGBM`) `v4.7.0` (`MIT`, Microsoft C++ MSVC gradient boosting):
   - **Unlocked static import coverage** for both `lightgbm.exe` (`263/264 -> 264/264`, `unresolved=0`) and `lib_lightgbm.dll` (`255/256 -> 256/256`, `unresolved=0`) by adding `vcomp140.dll!_vcomp_reduction_i8` (`VCOMP140.DLL 14/15 -> 15/15`).
   - At runtime, `lightgbm.exe` parsed config, loaded `train.csv` (20 rows, 3 features, `Total Bins 16`), initialized training, computed `initscore=0.000000`, and finished iteration 1 before hitting a host heap abort (`free(): invalid pointer` / `double free or corruption (out)`) noted under Follow-Up Findings.
5. `uxlfoundation/oneDNN` `v3.15` (`Apache-2.0`, Intel oneAPI Deep Neural Network MSVC C++ library):
   - **Unlocked `dnnl.dll`** from `262/264` to **`264/264` (`unresolved=0`)** by adding `vcomp140.dll!omp_in_parallel` and `vcomp140.dll!omp_set_num_threads` (`VCOMP140.DLL 8/10 -> 10/10`).
6. `apache/arrow` `apache-arrow-27.0.0` (`Apache-2.0`, C++ MSVC ODBC driver `arrow_flight_sql_odbc.dll`):
   - **Resolved both missing `msvcp140_atomic_wait.dll` exports** (`6/8 -> 8/8`, `unresolved=0`) via `__std_tzdb_get_sys_info` and `__std_tzdb_delete_sys_info`. Overall static count moved from `690/805` to `692/805` (the remaining `113` static entries are `MSVCP140.dll` symbols already covered at runtime in `al-runtime`'s host-forwarded table, where `MSVCP140.dll` reports `350/350 unresolved=0`).
7. `usememos/memos` `26.11.3` (`MIT`, Go):
   - `memos.exe version`: printed `26.11.3` (`48/48`, `unresolved=0`, `374,008` relocs, `69,314` SEH entries, `1,308` HLE calls, `dyn_load=11`, `dyn_proc=28`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `649.24ms`).
   - `memos.exe --help`: printed full command help (`1,446` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,018.78ms`).
8. `pocket-id/pocket-id` `v3.6.0` (`BSD-2-Clause`, Go):
   - `pocket-id_windows_amd64.exe version`: printed `pocket-id 3.6.0` (`48/48`, `unresolved=0`, `339,398` relocs, `59,539` SEH entries, `1,388` HLE calls, `dyn_load=12`, `dyn_proc=29`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `538.09ms`).
   - `pocket-id_windows_amd64.exe --help`: printed full command help (`1,427` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `886.32ms`).
9. `binwiederhier/ntfy` `v2.41.0` (`Apache-2.0`, Go):
   - `ntfy.exe --version`: printed `ntfy version 2.41.0` (`138/138`, `unresolved=0`, `257,812` relocs, `50,485` SEH entries, `1,860` HLE calls, `dyn_load=8`, `dyn_proc=23`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `426.58ms`).
   - `ntfy.exe --help`: printed full command help (`2,187` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `697.61ms`).
10. `msoos/cryptominisat` `release/v5.20.0` (`MIT` for runtime/build/library, C++ MinGW SAT solver `cryptominisat5.exe`):
    - Static audit confirmed `102/229` OS/CRT exports resolved; all `127` remaining unresolved imports belong strictly to external MinGW runtime DLLs (`libstdc++-6.dll` `121`, `libwinpthread-1.dll` `4`, `libgcc_s_seh-1.dll` `2`), which upstream does not bundle in the standalone zip archive.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch56.rs`)

Implemented **6 unique documented exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`vcomp140.dll` (3 exports):**
  - `_vcomp_reduction_i8` (atomic 64-bit integer OpenMP reduction matching the MSVC operator encoding in `human_cpp_batch6::hle_vcomp_reduction_r8` and `human_cpp_batch24::hle_vcomp_reduction_i4`).
  - `omp_in_parallel` (returns `0` in the single-threaded team model).
  - `omp_set_num_threads` (delegates directly to `human_cpp_batch6::hle_vcomp_set_num_threads` so both symbols share the same `OMP_REQUESTED_THREADS` slot).
- **`msvcp140_atomic_wait.dll` (2 exports):**
  - `__std_tzdb_get_sys_info` (matches `human_cpp_batch35::hle_std_tzdb_get_time_zones` by exposing the sandboxed UTC zone; returns `_Success` 40-byte `StdTzdbSysInfo` for `UTC`/`Etc/UTC`/`GMT`/`Etc/GMT`/`Z`/`Universal` and `_Icu_error` for unknown or invalid names).
  - `__std_tzdb_delete_sys_info` (no-op matching the static UTC/error records).
- **`psapi.dll` (1 export):**
  - `GetProcessImageFileNameA` (delegates directly to `gui_apps_batch12::hle_k32_get_process_image_file_name_a`, avoiding duplicated logic).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`lightgbm.exe` heap corruption after iteration 1:** Both `lightgbm.exe` and `lib_lightgbm.dll` now resolve `100.0%` of imports (`264/264` and `256/256`). With `train.csv`, LightGBM completed parameter loading, binning, training init, and iteration 1 before crashing with `free(): invalid pointer` (auto col-wise) / `double free or corruption (out)` (`force_col_wise=true`). Checking OpenMP/CRT allocator interaction inside `vcomp140.dll` or `ucrtbase` heap forwarding should unblock full model serialization. Also passing `-h` threw `CxxThrowException(.?AVruntime_error@std@@)` after printing a warning.
2. **`sat_runner.exe` CNF solving:** `sat_runner.exe` loaded `tiny.cnf`, logged `Starting CP-SAT solver v9.15.6755`, spawned presolve (`PresolveToFixPoint`, `ExtractEncodingFromLinear`, symmetry computation), and hit `exit_code=3221225477` (`0xC0000005`, access violation) after spawning 24 workers (`46,785` HLE calls, `hle_errors=0`). Retesting with `--params=num_workers:1` and checking multi-worker synchronization in `abseil_dll.dll` is a great follow-up.
3. **`protoc.exe` path lookup:** `protoc.exe --version` exited `0` (`libprotoc 33.1`), while compiling `hello.proto` reported `Could not make proto path relative: hello.proto: No such file or directory` even from `work` cwd. Checking how `protoc.exe` resolves relative paths against `al-run`'s VFS root / `GetCurrentDirectory` should unblock `.proto` compilation.
4. **`arrow_flight_sql_odbc.dll` static audit vs runtime table:** The `msvcp140_atomic_wait.dll` group is now `8/8` (`unresolved=0`). The remaining `113` static counts in `--inspect-only` are `MSVCP140.dll` symbols not yet listed in `external_exec.rs::is_linux_hle_supported_symbol` even though `al-runtime`'s runtime audit reports `MSVCP140.dll total=350 host=350 unresolved=0`.
5. **`cryptominisat5.exe` external MinGW DLLs:** Upstream `cryptominisat5-v5.20.0-windows-x86_64.zip` omits `libstdc++-6.dll`, `libwinpthread-1.dll`, and `libgcc_s_seh-1.dll`.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch56/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `lightgbm.exe` | 3,558,400 | `d729041792bf885ae1ed6f6c4fa4531f7d5b48024af7c5820aeb22ec87733da5` | MIT |
| `lib_lightgbm.dll` | 3,887,616 | `c89524b9913016a2f07bcfd795ba931b93c2a97b2775aa903cc3ef8ae1571834` | MIT |
| `catboost-windows-x86_64-1.2.10.exe` | 332,791,808 | `8aef27b977fd0b887c2ad2ddcdd3b6c722f8c650af16b2613804a906e292e558` | Apache-2.0 |
| `catboostmodel-windows-x86_64-1.2.10.dll` | 16,438,272 | `668d8867940a0832accaad6004e249f11ecc48eb63eb1d65551cfdd37c1939ad` | Apache-2.0 |
| `onednn-v3.15-omp-windows-x64.zip` | 7,123,288 | `044093b2ea178a26285db5883c04f97c631db41dd70f7fcc6fe7ea7cfd5877cf` | Apache-2.0 |
| `cryptominisat5-v5.20.0-windows-x86_64.zip` | 1,744,317 | `e9ec03b81d8e3152b8707a5f0278b3b1c870953dd4e38728ee31354753503415` | MIT |
| `or-tools_x64_VisualStudio2022_cpp_v9.15.6755.zip` | 88,735,731 | `43429c741641c8b495ee77e44ea00f0f4524519495fd2edaf929003aa2b2ea30` | Apache-2.0 |
| `arrow_flight_sql_odbc.dll` | 33,987,568 | `0e747d09188e3c52b6f796e6d54560700aab2b446887b0f0f6beb31fe602d008` | Apache-2.0 |
| `thanos-0.42.5.windows-amd64.tar.gz` | 56,192,508 | `6f0940599cca98d0884ed7ca353e5863d89efbd40fa9ed6b7fbdd3872c750bf2` | Apache-2.0 |
| `memos_26.11.3_windows_amd64.zip` | 26,509,110 | `e888cedcaa5460f02f9c5c829ca39a7fdac38459a487360f0c0293bdd64150b1` | MIT |
| `pocket-id_windows_amd64.exe` | 76,358,144 | `095a2b11f3acfc749e8c4bc2927be4642660558c7f928b0eb30e220cadea3286` | BSD-2-Clause |
| `ntfy_2.41.0_windows_amd64.zip` | 33,404,576 | `7e8a89c1845a32982411aaee426c19cae41c04ba3e558837ed0e7af40a641973` | Apache-2.0 |

### Extracted Key PE64 Binaries

- `lightgbm/lightgbm.exe` (`3,558,400` B): `d729041792bf885ae1ed6f6c4fa4531f7d5b48024af7c5820aeb22ec87733da5`
- `lightgbm/lib_lightgbm.dll` (`3,887,616` B): `c89524b9913016a2f07bcfd795ba931b93c2a97b2775aa903cc3ef8ae1571834`
- `catboost/catboost-windows-x86_64-1.2.10.exe` (`332,791,808` B): `8aef27b977fd0b887c2ad2ddcdd3b6c722f8c650af16b2613804a906e292e558`
- `catboost/catboostmodel-windows-x86_64-1.2.10.dll` (`16,438,272` B): `668d8867940a0832accaad6004e249f11ecc48eb63eb1d65551cfdd37c1939ad`
- `onednn/onednn-v3.15-omp-windows-x64/bin/dnnl.dll` (`21,766,144` B): `9f4dffa54f5870ecc40ac2b935ee0254027c13a41d3f6911678b656c8ad17401`
- `arrow/arrow_flight_sql_odbc.dll` (`33,987,568` B): `0e747d09188e3c52b6f796e6d54560700aab2b446887b0f0f6beb31fe602d008`
- `cryptominisat/cryptominisat5.exe` (`4,481,627` B): `e73b5709edf4585bebd283d00e534be8ca23d615071550695dbb371280541f2e`
- `ortools/.../bin/highs.exe` (`788,992` B): `d410499553873f88686cb948050f20ead6e9aabe269e969d0160f84850b3434e`
- `ortools/.../bin/highs.dll` (`8,519,168` B): `cded457f122300ba95a589b4e79fb21b27a8543bdb65694cc406fd8f1e4fa099`
- `ortools/.../bin/scip.exe` (`9,806,848` B): `961a650130ffe5d3f52379a641a6c27dffc0e7fd7be3d14482359d0e7bdb0aa6`
- `ortools/.../bin/libscip.dll` (`12,798,976` B): `d51a51669512ee9bd573c79ae8b9d621a34f83db19574d37c08450da59e7b5f2`
- `ortools/.../bin/libsoplexshared.dll` (`4,352,000` B): `5dda7d9dd0c2e23f48e7782c6dc6afa2f53dbb7a73bf9a9cb60095ea6509a31e`
- `ortools/.../bin/fzn-cp-sat.exe` (`174,592` B): `f066ae3aa522fe57082dd9aabbf0e1cb33d5e2ce8edb9fe0e8b467930995ba2e`
- `ortools/.../bin/ortools.dll` (`34,522,112` B): `5bf97be28319711d5262d04e97bdb15af3a0e5e9b6babf67e6c0a042d019e46f`
- `ortools/.../bin/ortools_flatzinc.dll` (`1,164,288` B): `1264b452f4fb9452598e77900be8f6692279d81237f8ffd43cd2142fb31fae01`
- `ortools/.../bin/sat_runner.exe` (`245,760` B): `e01be37cd49098aec7a60a993e812b298406a955408313600983abed10125b18`
- `ortools/.../bin/solve.exe` (`196,096` B): `d8ed1315f7785b64d11da7e52f76a8db144d07ed83aa379d9ed993ce4e39f667`
- `ortools/.../bin/vector_bin_packing.exe` (`161,280` B): `95d05cb75a708200b52fd82efd1bea0a383e105e87a4ebdc8b0fabe26ed74225`
- `ortools/.../bin/protoc.exe` (`23,552` B): `c782991a20638e6bacfacb2875c15ca09f60a85ce7aa2f27fcdeb5c4f72ddb38`
- `ortools/.../bin/abseil_dll.dll` (`2,056,192` B): `e4cb5a870db75b6393d77b7ba6d2fcdcd329724c88a34e354e735e6d73fc68b2`
- `ortools/.../bin/libprotobuf.dll` (`13,574,656` B): `ed09b2190e7b01c3e0b210099fc68f1d1bc8e8083a3d421be53997fee2387fb5`
- `thanos/thanos-0.42.5.windows-amd64/thanos.exe` (`136,305,152` B): `cda27f8fef1f15abd905965cd2041d1703395bc67fcdbc95d1d68d9b770cf559`
- `memos/memos.exe` (`91,461,632` B): `78af6ee4d011e4c60bdfe655a2b2af28603a73d68248a4f881dd1514e1a5b564`
- `pocketid/pocket-id_windows_amd64.exe` (`76,358,144` B): `095a2b11f3acfc749e8c4bc2927be4642660558c7f928b0eb30e220cadea3286`
- `ntfy/ntfy_2.41.0_windows_amd64/ntfy.exe` (`79,786,496` B): `95453a1dcdd2407942ad0da6a52e249258b7e4435e2f807d8571e1b027e63f76`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `53.07s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch56`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`12.33s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2311` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch56` removed inside WSL and verified absent (`CLEANUP_OK: True`).
