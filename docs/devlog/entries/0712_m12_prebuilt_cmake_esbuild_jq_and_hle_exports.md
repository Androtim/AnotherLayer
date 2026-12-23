# Entry #712: M12 Prebuilt `cmake.exe`, `esbuild.exe`, and `jq-windows-amd64.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry712-m12-prebuilt-cmake-esbuild-jq-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-tested three unmodified official prebuilt Windows x64 open-source toolchains (zero recompilation, zero new external crates, permissive licenses) under `al-run --exec <exe> --no-gpu` on Linux WSL: `Kitware/CMake` `v4.5.2` (`BSD-3-Clause`, C++ MSVC), `evanw/esbuild` `0.28.2` (`MIT`, Go), and `jqlang/jq` `jq-1.8.2` (`MIT`, C).

All three binaries resolved `100.0%` of their PE64 imports (`unresolved=0`) out of the box with no new HLE exports needed under `crates/al-hle/src/win64_os_ext/`:

- **`Kitware/CMake` `v4.5.2` (`BSD-3-Clause`, C++ MSVC, `cmake.exe`):** Resolved `369/369` imports (`hle=38`, `host=322`, `hle_stubbed=9`, `unresolved=0`). Passed `--version`, `-E sha256sum`, `-E tar cf` and `-E tar tf`, `-P script.cmake` (file I/O, math, bitwise math, regex replace/matchall, list sorting, string and file SHA-256 hashing, and JSON parsing/mutation), and Ninja project configuration (`-S fixtures/cmake_proj -B out/cmake/cfg_none -G Ninja -DCMAKE_MAKE_PROGRAM=cmake/bin/ninja.exe` with `LANGUAGES NONE`, generating `build.ninja` and `info.txt`). Also surfaced one genuine runtime-only bug outside `win64_os_ext/`: `-E tar xf` fails when parent directories do not exist yet because `io_err_to_win32` in `crates/al-runtime/src/linux64_exec.rs` maps every `NotFound` to `ERROR_FILE_NOT_FOUND` (`2`) instead of `ERROR_PATH_NOT_FOUND` (`3`). Pre-creating `fixtures/cmake/` unlocked byte-exact tar extraction (`exit_code=0`).
- **`evanw/esbuild` `0.28.2` (`MIT`, Go, `esbuild.exe`):** Resolved `50/50` imports (`hle=10`, `host=40`, `hle_stubbed=0`, `unresolved=0`). Passed `--version` and bundled plus minified a multi-file TypeScript (`index.ts`, `math.ts`, `format.ts`) and CSS (`styles.css`) project with v3 source maps (`--bundle --minify --sourcemap --platform=node --outfile=out/esbuild/out.js`) in `325ms` guest-reported build time (`715.36ms` runtime wall). Every generated JS, CSS, and `.map` artifact passed independent Python checks.
- **`jqlang/jq` `jq-1.8.2` (`MIT`, C, `jq-windows-amd64.exe`):** Resolved `214/214` imports (`hle=10`, `host=204`, `hle_stubbed=0`, `unresolved=0`). Passed `--version`, regex filtering with arithmetic scoring and descending sort, `group_by` aggregation across regions, `@csv` formatting, and `--stream` leaf event output over JSON fixtures. Every query matched independent Python output verbatim.

## Official Binaries

All downloaded archives, extracted binaries, fixtures, scripts, logs, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w112_712/`.

- `cmake-4.5.2-windows-x86_64.zip` (`v4.5.2`, `56,586,402` B): `146cb18047db605762c0ac1297fc52236d6d03ac0b866a40bbd680534d96d01d`
  - `https://github.com/Kitware/CMake/releases/download/v4.5.2/cmake-4.5.2-windows-x86_64.zip`
  - Extracted `bin/cmake.exe` plus `1,795` files from `share/cmake-4.5/Modules/` and `share/cmake-4.5/Templates/`.
- `esbuild-win32-x64-0.28.2.tgz` (`@esbuild/win32-x64` `0.28.2`, `4,829,680` B): `7286c3611b6f1f4c4d9ec90adcbc478407ff0d28ead96567f361d53e67613e19`
  - `https://registry.npmjs.org/@esbuild/win32-x64/-/win32-x64-0.28.2.tgz`
  - npm dist integrity: `sha512-5ebpxr3nWMzrL/rnUI755Jkuee0bHL/Gq0WTF9lvcpv73wAp5eu8MfBUgWK9bhWvZjj7yX8etf/8tI8Ney695g==`
- `jq-windows-amd64.exe` (`jq-1.8.2`, `1,035,264` B): `a6fc67fedaf9128a3309a1e2ebb8b986aeccf70122ee46d2cb4849e423f0c627`
  - `https://github.com/jqlang/jq/releases/download/jq-1.8.2/jq-windows-amd64.exe`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `cmake.exe` | `v4.5.2` | BSD-3-Clause | `14,343,760` B | `b361b6cd4a59fbc81066214c286e22bdef04baafb29d942aa66620d3a17c11ae` | 7 sections, 261 reloc blocks / 23,502 entries, 5,028 B TLS (0 callbacks), 27,308 SEH, 2,694,997 insns, 369 imports (14 DLLs, `369/369`, `hle_stubbed=9`) |
| `esbuild.exe` | `0.28.2` | MIT | `11,694,592` B | `c7bee37877d0aa6a046e52783fa0a2cf1a9ce5579d68bb3083bda99d4bff18ef` | 8 sections, 279 reloc blocks / 50,660 entries, no TLS, 7,949 SEH, 1,222,213 insns, 50 imports (1 DLL, `50/50`, `hle_stubbed=0`) |
| `jq-windows-amd64.exe` | `jq-1.8.2` | MIT | `1,035,264` B | `a6fc67fedaf9128a3309a1e2ebb8b986aeccf70122ee46d2cb4849e423f0c627` | 10 sections, 16 reloc blocks / 1,358 entries, 16 B TLS (3 callbacks), 1,344 SEH, 132,546 insns, 214 imports (14 DLLs, `214/214`, `hle_stubbed=0`) |

## HLE Status & Runtime-Only Diagnosis

No edits were needed in `crates/al-hle/src/win64_os_ext/` (zero missing exports across all three binaries, and zero stubbed or unhandled runtime calls recorded in `esbuild_trace.json`, `cmake_script_trace.json`, or `tar_xf_trace.json`).

### Runtime-Only Issue Found (Not Edited Here): `ERROR_PATH_NOT_FOUND` in `io_err_to_win32`

When `cmake.exe -E tar xf bundle.tar` ran inside a fresh `out/cmake/untar/` directory without pre-created subdirectories, it failed with:

```text
CMake Error: Problem with archive_write_header(): Can't create '\\?\D:\fixtures\cmake\sample.json'
CMake Error: Current file:
  fixtures/cmake/sample.json
CMake Error: Problem extracting tar:
  bundle.tar
```

- **Root cause:** `crates/al-runtime/src/linux64_exec.rs` lines 1414-1430 (`io_err_to_win32`) maps every `std::io::ErrorKind::NotFound` to `ERROR_FILE_NOT_FOUND` (`2`). On Windows, opening a file inside a missing directory returns `ERROR_PATH_NOT_FOUND` (`3`). CMake's bundled `libarchive` relies on `ERROR_PATH_NOT_FOUND` to trigger recursive parent-directory creation before retrying file creation.
- **Evidence:** Pre-creating `out/cmake/untar/fixtures/cmake/` caused the exact same `cmake.exe -E tar xf bundle.tar` command to succeed immediately (`exit_code=0`, `hle_errors=0`, `wx_violations=0`) and extract both files with matching SHA-256 hashes.
- **Scope note:** `crates/al-runtime/` was intentionally left untouched to stay strictly disjoint from sibling work.

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry712-m12-prebuilt-cmake-esbuild-jq-and-hle-exports` (branched from `e69efb9`). Every passing run reported `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

### `Kitware/CMake` `v4.5.2` (C++ MSVC, BSD-3-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cmake.exe --version` | `0` (`ExitProcess`) | `7,221` / `0` | `0` | `2,900.57ms` | Printed `cmake version 4.5.2` (clean after extracting `Modules/` and `Templates/`) |
| `cmake.exe -E sha256sum fixtures/cmake/sample.json` | `0` (`ExitProcess`) | `4,740` / `0` | `0` | `2,857.38ms` | Exact SHA-256 match `d3bf2223...f6bb89` |
| `cmake.exe -E tar cf out/cmake/bundle.tar fixtures/cmake/sample.json fixtures/cmake/script.cmake` | `0` (`ExitProcess`) | `5,008` / `0` | `0` | `3,503.05ms` | Created `5,632` B archive |
| `cmake.exe -E tar tf out/cmake/bundle.tar` | `0` (`ExitProcess`) | `4,899` / `0` | `0` | `1,985.66ms` | Listed both entries cleanly |
| `cmake.exe -E tar xf bundle.tar` (without pre-created subdirs) | `1` (`ExitProcess`) | `4,980` / `0` | `0` | `4,263.49ms` | Blocked by `ERROR_FILE_NOT_FOUND` vs `ERROR_PATH_NOT_FOUND` in `al-runtime` |
| `cmake.exe -E tar xf bundle.tar` (with `fixtures/cmake/` pre-created) | `0` (`ExitProcess`) | `4,957` / `0` | `0` | `1,944.59ms` | Byte-exact SHA-256 round-trip on both extracted files |
| `cmake.exe -P fixtures/cmake/script.cmake` | `0` (`ExitProcess`) | `13,675` / `0` | `0` | `1,548.14ms` | `total=120`, `avg=24`, `bitwise=442`, `weight_sum=100`, exact JSON match in Python |
| `cmake.exe -S fixtures/cmake_proj -B out/cmake/cfg_none -G Ninja -DCMAKE_MAKE_PROGRAM=cmake/bin/ninja.exe` | `0` (`ExitProcess`) | `29,172` / `0` | `0` | `25,841.14ms` | `CMAKE_CFG_NONE_OK sum=100`, wrote `build.ninja` (`4,342` B) and `info.txt` (`53` B) |

Note on `cmake_proj`: an initial draft used the variable name `ITEMS` in `foreach(V IN LISTS ITEMS)`, which CMake parses as the reserved `ITEMS` keyword (`sum=0`); renaming the variable to `VALS` yielded the expected `sum=100` in both stdout and `info.txt`. The cached `ninja.exe` binary was copied from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w103_677/bin/ninja.exe` into `w112_712/cmake/bin/ninja.exe`.

Trace check: `cmake_script_trace.json` recorded `handled=13675`, `stubbed=0`, `unhandled=0`, `errors=0`, `faults=0`. `tar_xf_trace.json` recorded `handled=4990`, `stubbed=0`, `unhandled=0`, `errors=0`, `faults=0`.

### `evanw/esbuild` `0.28.2` (Go, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `esbuild.exe --version` | `0` (`ExitProcess`) | `503` / `0` | `0` | `9,266.51ms` | Printed `0.28.2` (`dyn_load=6`, `dyn_proc=14`) |
| `esbuild.exe fixtures/esbuild/src/index.ts --bundle --minify --sourcemap --platform=node --outfile=out/esbuild/out.js` | `0` (`ExitProcess`) | `3,055` / `0` | `0` | `715.36ms` | `out.js` (`1,177` B), `out.css` (`465` B), `out.js.map` (`3,885` B), `out.css.map` (`985` B) in `325ms` |

Verified in Python: `out.js.map` is source map `v3` referencing all 3 TypeScript files (`index.ts`, `math.ts`, `format.ts`, `35` names, `mappings` length `1,207`) and linked via `//# sourceMappingURL=out.js.map`; `out.css.map` is source map `v3` referencing `styles.css` (`mappings` length `308`) and linked via `/*# sourceMappingURL=out.css.map */`; minified JS exports `runReport` and minified CSS retains `--bg-surface: #f7f4ee` and `.summary-card`. Trace check (`esbuild_trace.json`): `handled=2600`, `stubbed=0`, `unhandled=0`, `errors=0`, `faults=0` (`dyn_load=8`, `dyn_proc=27`).

### `jqlang/jq` `jq-1.8.2` (C, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `jq-windows-amd64.exe --version` | `0` (`crt_exit`) | `63` / `0` | `0` | `628.31ms` | Printed `jq-1.8.2` |
| `jq-windows-amd64.exe -c -f fixtures/jq/q1.jq fixtures/jq/records.json` | `0` (`crt_exit`) | `16,271` / `0` | `0` | `8,747.94ms` | Filtered + regex + scored + sorted `6` records (exact Python parity) |
| `jq-windows-amd64.exe -c "<group_by>" fixtures/jq/records.json` | `0` (`crt_exit`) | `15,839` / `0` | `0` | `4,283.57ms` | Aggregated `3` region groups (exact Python parity) |
| `jq-windows-amd64.exe -r -f fixtures/jq/q3.jq fixtures/jq/records.json` | `0` (`crt_exit`) | `15,826` / `0` | `0` | `781.30ms` | Formatted `9` `@csv` rows (exact Python parity, preserving JSON float literals) |
| `jq-windows-amd64.exe -c --stream "select(length == 2)" fixtures/jq/stream_input.json` | `0` (`crt_exit`) | `14,999` / `0` | `0` | `687.32ms` | Emitted `12` leaf path/value events (exact Python parity) |

Note: `q1.jq` and `q3.jq` used `-f` because Windows command-line argument parsing strips unescaped nested double quotes inside regex/string literals passed inline through `--guest-args`.

## Fixture & Output SHA-256 Hashes

### Fixtures
- `fixtures/cmake/sample.json` (`212` B): `d3bf2223fdc0ed46d2d2974f921c3b91d1370746a9c0028eeb38b40912f6bb89`
- `fixtures/cmake/script.cmake` (`2,570` B): `723f428df643edc0495d9f816d72e076e5ddd4a3d9aaaa0f9e76d1158e6bed7e`
- `fixtures/cmake_proj/CMakeLists.txt` (`343` B): `b8fd5e8cb50daf9e171990296e6453932598dfc3c8bcc37a9f1befac1f0ce5ad`
- `fixtures/cmake_proj/info.txt.in` (`61` B): `bee87240842a67c86c89e16152f3af0f1648d336261482cc1c4df3f3c8bd4138`
- `fixtures/esbuild/src/index.ts` (`934` B): `9fc1c7a187dc321a7820e000c88f4ee89d38cee706157adbc69f83f28f4c4bfb`
- `fixtures/esbuild/src/math.ts` (`598` B): `42032acba3652becd509f6634b8f20b6be5feb2d55631c3bcd78ca3a09e2d793`
- `fixtures/esbuild/src/format.ts` (`453` B): `eeee628aafcd9814900344814e2d5bf7b95bf83b70802d98aa148adce0942273`
- `fixtures/esbuild/src/styles.css` (`515` B): `d1f51d57ed7abfd599cc3aa619d3a639bf413a80bba744fece865ee30de2a4de`
- `fixtures/jq/records.json` (`1,935` B): `a822852ea3a81bad9268415f201cb4ed1639eafd283b63005858385ec4b65df3`
- `fixtures/jq/stream_input.json` (`187` B): `6a92e9c774f1d764bff7a063cae4623bd3933d2087c1079089cea9f230d27136`
- `fixtures/jq/q1.jq` (`170` B): `ec5fe0d8137a4ff4d7ae22d18a353876788746a619d48428a87f9c3ae7dafc77`
- `fixtures/jq/q3.jq` (`80` B): `e66e6dfadb538d4b23be3221ad907124c125d17b8ddd3ac71f3a0824e49a8818`

### Outputs
- `out/cmake/bundle.tar` (`5,632` B): `11cb115eef532fab402a838b18e6cff892883cf063084a05825efb49b5713fe7`
- `out/cmake/script_result.json` (`396` B): `3578fc3033482e989b7b24317809fdc3563a5d98d10203fe5e20d15e49825058`
- `out/cmake/cfg_none/build.ninja` (`4,342` B): `cffa8816ab489ead3bd97ae7f9815ba6edb619c98dab476f24aea8b7fc78d15c`
- `out/cmake/cfg_none/info.txt` (`53` B): `523052d3d87e19baa6005c289586b269d5826d9e7609937cbbfc7487feb5709a`
- `out/esbuild/out.js` (`1,177` B): `ad8da18c37bb3b2af731dd956ea2ce99e8b52aaf386f0e85588949941ad91939`
- `out/esbuild/out.css` (`465` B): `a0d900297c961cd80f4eb1ce794d27406aeefe12fa7d7618c21b274eadac8861`
- `out/esbuild/out.js.map` (`3,885` B): `129251c934211788fefa4644461ce9db0f0cf45d1ed56dc39eec6a901b37a6d4`
- `out/esbuild/out.css.map` (`985` B): `12905331182a5b39e76016cb0c6dde257009479b3dad45bb33196a1564429e76`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `1m 27s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings; `1m 49s`).
  - `cargo test -p al-hle -j 2 --lib -q`: passed (`1168 passed; 0 failed; 1 ignored; 12.26s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.03s`).
  - `cargo run -p xtask -- policy`: `PASS (1338 files scanned under /mnt/d/AnotherLayer-wt-712)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-712)`.
