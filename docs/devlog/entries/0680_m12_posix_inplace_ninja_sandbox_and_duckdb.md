# Entry #680: M12 Backslash POSIX Paths, Ninja `-C` Sandbox, and Prebuilt `duckdb.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry680-m12-posix-inplace-ninja-sandbox-and-duckdb`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed both `crates/al-runtime/src/linux64_exec.rs` path and sandbox blockers recorded in Entry #677, added unit tests in `crates/al-runtime/src/linux64_exec/tests.rs`, live-verified unmodified cached `yq.exe` and `bin/ninja.exe -C fixtures`, and ran unmodified official prebuilt `duckdb.exe` `v2.0.1` (`duckdb/duckdb`, MIT, C++ MSVC, zero recompilation, zero new external crates) on Linux WSL with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, and full Python parity across every workload.

No files outside `crates/al-runtime/src/linux64_exec*` and this devlog entry were modified.

## Runtime Fixes (`crates/al-runtime/src/linux64_exec.rs`)

1. **Adaptive resolution for single-leading-backslash POSIX paths (`resolve_guest_path_adaptive`):**
   - Go's Windows `filepath` converts forward slashes to backslashes when constructing sibling temporary filenames for atomic `-i` replacement, passing `\mnt\d\...\.yq-inplace-<rand>` or `\tmp\.yq-inplace-<rand>` while the active guest CWD is `D:\`.
   - Added `normalize_backslash_posix_path`, `is_single_leading_backslash_path`, `path_exists_or_parent_is_dir`, and `resolve_guest_path_adaptive`, routed through `resolve_linux_path`, `set_guest_cwd`, and `guest_full_path_str`.
   - Win32 drive-relative paths that exist (or whose parent exists) on the mounted drive stay on that drive. Only when a driveless single-leading-backslash path and its parent are absent on the mounted drive does the resolver check the normalized host POSIX path (requiring the target or a non-root parent directory to exist).
   - Traversal (`..`), UNC (`\\server\share`, `//server/share`, `\\?\UNC\...`), and unmounted drive letters (`Z:\...`) remain strictly rejected (`INVALID_GUEST_HOST_PATH`).
   - Avoids any hardcoded `/tmp` or `/mnt` prefix list, so it adapts cleanly to any host POSIX layout without hijacking real Win32 rooted directories on `D:\`.

2. **Sandboxed PE32+ child resolution inside active guest CWD and mounted workspace roots (`resolve_sandboxed_pe64_target`, `resolve_sandboxed_child_cwd`):**
   - Added `canonical_sandbox_mount_roots` (collecting canonicalized `T:\`, `D:\`, and `C:\` mount roots and refusing the host filesystem root `/`), `resolve_strict_sandbox_posix_path`, and `resolve_strict_sandbox_path`.
   - When `ninja.exe -C <subdir>` updates the guest CWD via `SetCurrentDirectoryA/W` to either a Win32 path (`D:\fixtures`) or a POSIX path inside a mounted root (`/mnt/d/.../fixtures`), `resolve_sandboxed_pe64_target` now searches relative targets (including mixed `/` and `\` separators) inside that active guest CWD and inside mounted workspace roots, and `resolve_sandboxed_child_cwd` forwards that validated directory to the spawned child process.
   - Outside-root host binaries (including running `bin/ninja.exe -C /mnt/d/.../fixtures` from `/tmp` where `D:\` is `/tmp`), symlinks escaping mounted roots, traversal escapes (`..`), and UNC targets remain strictly rejected with `ERROR_ACCESS_DENIED (5)`.

## Official Binaries

All new downloads, fixtures, outputs, and traces were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w104_680/`. Cached `yq.exe` and `ninja.exe` were reused unmodified from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w103_677/`.

- `duckdb-cli-windows-amd64.zip` (`19,890,817` B): `9df372514a06e9edbdca294cc43fdfbfc4e80799c8292d0964239cfcbb8718cf`
  URL: `https://github.com/duckdb/duckdb/releases/download/v2.0.1/duckdb-cli-windows-amd64.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `duckdb.exe` | `v2.0.1` (`Cyanoptera`, `8d78114e90`) | MIT | `62,862,632` B | `b2b1e558a07c2a5978d01b52b1738b1573019b79b701e497a1a11631324cd924` | 9 sections, 406 reloc blocks / 52,072 relocs, 1 TLS callback, 178,523 SEH, 190 imports across 3 DLLs (`hle=31 host=157 unresolved=0`) |
| `yq.exe` | `v4.55.1` (cached) | MIT | `16,006,656` B | `a9d709afb70d6ac5dc1a4e710560158c856b62041ca2759aa7fdb2b1f8929878` | Reused unmodified from Entry #677 |
| `ninja.exe` | `v1.13.2` (cached) | Apache-2.0 | `603,648` B | `e52a7ad9538d9618c67a0bd777964e2eec8a30f68b810a2f6adce1f2daf847b8` | Reused unmodified from Entry #677 |

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot1/debug/al-run` built from branch `entry680-m12-posix-inplace-ninja-sandbox-and-duckdb` (based on `6739f31`).

### Fixed Blocker 1: `yq.exe -i` on Absolute POSIX Paths

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `-i` `/mnt/d/.../yq_abs_mntd.yaml` (run from `/tmp`) | `0` (`ExitProcess`) | `824` / `0` | `0` | `296.13 ms` | Updated `version: 0.5` and appended `verified` (`PASS=True`) |
| `-i` `/tmp/yq_abs_tmp_680.yaml` (run from `w103_677/`) | `0` (`ExitProcess`) | `598` / `0` | `0` | `281.63 ms` | Updated `version: 0.5` and appended `verified` (`PASS=True`) |

### Fixed Blocker 2: `bin/ninja.exe -C <subdir>` Live 4-Step DAG

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `bin/ninja.exe -C fixtures -f build_live.ninja -v` (relative) | `0` (`ExitProcess`) | `823` / `0` | `0` | `4043.68 ms` | Spawned `tcc.exe` (`a.o`, `b.o`, `app.exe`) and `lua54.exe` (`stamp.txt`); all 4 outputs built |
| `bin/ninja.exe -C /mnt/d/.../fixtures -f build_live.ninja -v` (POSIX inside `D:\`) | `0` (`ExitProcess`) | `799` / `0` | `0` | `3812.48 ms` | Spawned `tcc.exe` (`b.o`, `a.o`, `app.exe`) and `lua54.exe` (`stamp.txt`); all 4 outputs built |
| `bin/ninja.exe -C /mnt/d/.../fixtures -f build_live.ninja build/stamp.txt` (from `/tmp`) | `1` (`ExitProcess`) | `493` / `0` | `0` | `9929.78 ms` | Properly denied outside `D:\` root (`hle.child_process_denied`, `Access is denied.`) |
| `fixtures/build/app.exe` (Ninja+TCC output) | `0` (`crt_exit`) | `5` / `0` | `0` | `893.46 ms` | Exited `0` with `0` errors |

### New Prebuilt App: `duckdb.exe v2.0.1` (C++ MSVC, MIT)

Every workload ran with zero runtime blockers and required zero changes to `al-hle` or `al-runtime`.

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `611,608` / `0` | `0` | `2621.70 ms` | `v2.0.1 (Cyanoptera) 8d78114e90` |
| In-memory CSV `GROUP BY` aggregations (`-json`) | `0` (`ExitProcess`) | `726,026` / `0` | `0` | `2271.74 ms` | Python parity `True` (`north`: 4/445.74, `south`: 3/546.25, `west`: 3/410.0) |
| In-memory JSON window functions (`ROW_NUMBER`, running `SUM`) | `0` (`ExitProcess`) | `725,834` / `0` | `0` | `2231.46 ms` | Python parity `True` (all 10 rows) |
| On-disk `analytics.duckdb` + export CSV/JSON/Parquet | `0` (`ExitProcess`) | `755,242` / `0` | `0` | `6047.27 ms` | Wrote `.duckdb` (`536,576` B), `.csv` (`374` B), `.json` (`910` B), `.parquet` (`944` B, `PAR1` header/footer) |
| Reopen `analytics.duckdb` + `read_parquet` | `0` (`ExitProcess`) | `701,587` / `0` | `0` | `2716.66 ms` | `db_rows=10`, `db_sum=1401.99`, `pq_rows=10`, `pq_sum=1401.99` (Python parity `True`) |

Python parity summary: `csv=True json=True agg=True win=True parquet_magic=True reopen_and_pq=True`.

## Generated Output SHA-256 Hashes

- `w104_680/out/analytics.duckdb` (`536,576` B): `542c45e3d47887bc15d28fa207f9d652961602040af613e7ad8530617b94b1f8`
- `w104_680/out/orders_out.csv` (`374` B): `b24f02edc6264a9d194f2a6afef76cf4ae1e81477d43efd3fea1a3f2a2731675`
- `w104_680/out/orders_out.json` (`910` B): `b50f069b5255bdd1503fd286998df151962af92dedb9067ec5041382009efda7`
- `w104_680/out/orders_out.parquet` (`944` B): `bacfa829343914a895b330857e811d5403ef47059018855bda9e8e85aec6ea32`
- `w103_677/fixtures/build/a.o` (`952` B): `237900d3104ece6755ca0d86223462427f139b4096836b6bff7092ee36d04fea`
- `w103_677/fixtures/build/b.o` (`1,080` B): `81b198a608cfb15ce5efb734621a57084f45d2bbb396760913e17c845592e8fb`
- `w103_677/fixtures/build/app.exe` (`2,048` B): `da934085916d6dd8aab474d706fff6cdbc866e8da47665b51650e144b1029ab3`

## Unit Tests & Verification

Added `backslash_posix_paths_and_sandboxed_subdir_child_targets` in `crates/al-runtime/src/linux64_exec/tests.rs` covering:
- `normalize_backslash_posix_path` acceptance and rejection (traversal, UNC, relative paths)
- `resolve_linux_path` and `guest_full_path_str` on Go-style backslash-converted POSIX paths outside `D:\` while preserving genuine Win32 rooted paths under `D:\`
- Rejection of traversal, UNC, and unmounted drives (`INVALID_GUEST_HOST_PATH`)
- `resolve_sandboxed_pe64_target` and `resolve_sandboxed_child_cwd` for relative `-C fixtures`, POSIX `-C <ws>/fixtures`, and direct POSIX targets inside `D:\`
- Denial (`ERROR_ACCESS_DENIED`) for outside-root PE32+ binaries, symlink escapes, `/bin/sh`, traversals, and UNC targets

Checks:
- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (`9.70s`, 0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed (`FMT_OK`)
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (`54.51s`, 0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`257 passed; 0 failed; 2 ignored; 16.96s`, including `pre_emit_hle_catalog_has_no_duplicates` and `backslash_posix_paths_and_sandboxed_subdir_child_targets`)
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`7m 27s`)
- Policy and devlog checks: verified inside `/mnt/d/AnotherLayer-wt-680` via `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`.
