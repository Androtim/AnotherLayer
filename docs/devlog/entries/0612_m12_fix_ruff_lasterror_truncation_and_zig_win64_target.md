# Entry #612: M12 Fix `ruff.exe` In-Place Truncation (`ERROR_ALREADY_EXISTS` + `SetFileTime`) and Re-Test `zig.exe` Win64 Target

**Date:** 2026-12-22
**Branch:** `entry612-m12-fix-ruff-lasterror-truncation-and-zig-win64-target`
**Milestone:** M12 (App Compatibility)

## Summary

Entry #610 caught a real Win32 `LastError` contract bug when running unmodified prebuilt `ruff.exe` (`0.17.8`): shrinking an existing Python file in place (`ruff format` or `ruff check --fix`) left stale trailing bytes at the end of the file because `GetLastError()` returned `0` instead of `ERROR_ALREADY_EXISTS` (`183`) after `CreateFileW` followed by `SetFileTime`.

This pass fixes that contract directly in `crates/al-runtime/src/linux64_exec.rs`, adds unit tests in `crates/al-runtime/src/linux64_exec/tests.rs`, re-verifies `ruff.exe` in-place formatting and fixing with zero stale trailing bytes, and re-tests unmodified `zig.exe 0.17.1` targeting `x86_64-windows-gnu`.

## Root Cause and Fix (`crates/al-runtime/src/linux64_exec.rs`)

1. **`open_linux_host_file_handle`:** Previously always called `set_last_error(0)` on success. It now checks `host_path.exists()` before opening when `creation_disposition` is `CREATE_ALWAYS` (`2`) or `OPEN_ALWAYS` (`4`), and sets `ERROR_ALREADY_EXISTS` (`183`) if the path already existed (or `0` when newly created). `CREATE_ALWAYS` continues to truncate via `.truncate(true)`.
2. **`filetime_100ns_to_system_time`:** Win32 treats `0xFFFF_FFFF_FFFF_FFFF` (`u64::MAX`) and `0xFFFF_FFFF_FFFF_FFFE` (`u64::MAX - 1`) as sentinel flags that disable or re-enable automatic timestamp updates without specifying a date. Because Linux `timespec.tv_sec` is signed 64-bit, `UNIX_EPOCH.checked_add` previously accepted those sentinels as far-future dates instead of ignoring them. Added `ft >= u64::MAX - 1` so they cleanly return `None`.
3. **`hle_set_file_time` (and `FileBasicInfo` class `0`):** Now tracks whether at least one real timestamp was supplied before calling `guard.file.set_times(times)`, avoiding empty `FileTimes` calls. On success (including the sentinel no-op path), `hle_set_file_time` no longer calls `set_last_error(0)`, so `ERROR_ALREADY_EXISTS` from `CreateFileW` survives across `SetFileTime` just like on Windows.
4. **Truncation check (`SetFileInformationByHandle` classes `5` and `6`):** Confirmed `FileAllocationInfo` (`5`) and `FileEndOfFileInfo` (`6`) call `guard.file.set_len(new_len)` and cleanly shrink open files to `0` or a shorter non-zero length.

### Unit Tests (`crates/al-runtime/src/linux64_exec/tests.rs`)

Added `entry612_create_file_already_exists_set_file_time_and_truncate`, covering:
- `filetime_100ns_to_system_time` returning `None` for `0`, `u64::MAX`, and `u64::MAX - 1`.
- `OPEN_ALWAYS` (`4`) returning `0` on a new file and `ERROR_ALREADY_EXISTS` (`183`) on an existing file without truncating.
- `SetFileTime` with `u64::MAX` and `u64::MAX - 1` leaving mtime unchanged and preserving `ERROR_ALREADY_EXISTS`.
- `SetFileTime` with a real timestamp updating mtime while still preserving `ERROR_ALREADY_EXISTS`.
- `SetFileInformationByHandle` `FileAllocationInfo` (`5`) truncating to `0` and `FileEndOfFileInfo` (`6`) truncating to `13` bytes.
- `CREATE_ALWAYS` (`2`) returning `0` on a new file, and truncating with `ERROR_ALREADY_EXISTS` on an existing file.
- `OPEN_EXISTING` (`3`) clearing `LastError` to `0` on success.

## Live Real-App Verification

All test outputs and temporary files stayed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w88_612/`.

### 1. Prebuilt `ruff.exe` (`0.17.8`) In-Place Rewrite

| Command | Result | Details |
| :--- | :--- | :--- |
| `format --no-cache sample_fmt.py` | PASS (`exit_code=0`) | Shrank `375 B -> 366 B`, ending cleanly with `print("score:", compute_score(values))`; `2,113` HLE calls, `hle_errors=0`, `wx_violations=0`, `wall=4551.08ms` |
| `format --no-cache --check sample_fmt.py` (2nd pass) | PASS (`exit_code=0`) | Reported `1 file already formatted`; `2,061` HLE calls, `hle_errors=0`, `wall=1762.76ms` |
| `check --no-cache sample_fmt.py` (2nd pass) | PASS (`exit_code=1`, expected) | Parsed cleanly with zero syntax errors; reported only real lint items (`I001`, `F401`, etc.) |
| `check --fix --no-cache pkg` (6 files) | PASS (`exit_code=1`, expected) | Fixed 18 safe issues across all 6 `mod_*.py` files; every file shrank `375 B -> 342 B` with zero stale trailing bytes; `48,349` HLE calls, `hle_errors=0`, `wall=2760.20ms` |
| `check --no-cache pkg` (2nd pass) | PASS (`exit_code=1`, expected) | All 6 files re-parsed cleanly with only the 2 unsafe diagnostics (`F841`, `E711`) per file |
| `format --no-cache grow.py` | PASS (`exit_code=0`) | Cleanly expanded `12 B -> 20 B` (`x = 1 + 2`, `y = 3 * 4`) |

### 2. Prebuilt `zig.exe` (`0.17.1`) Targeting `x86_64-windows-gnu`

| Command | Result | Details |
| :--- | :--- | :--- |
| `zig.exe build-exe hello.zig -target x86_64-windows-gnu -femit-bin=hello_win.exe --cache-dir zig-cache --global-cache-dir zig-global-cache` | Blocked at LLD (`exit_code=1`) | Built `compiler_rt.lib` cleanly in `zig-global-cache/o/7a3e69425b5145d85a6c38e1bd5b55cb/compiler_rt.lib`; `21,736,934` HLE calls, `hle_errors=0`, `wx_violations=0`, `wall=88589.30ms`; still stops with `error(link): DLL import library for -lntdll not found` (`DllImportLibraryNotFound`) |

Re-running with `--verbose-link` (`4,316,514` HLE calls, `hle_errors=0`, `wall=42146.48ms`) produced the same `DllImportLibraryNotFound` error. Passing `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` via Linux env alone did not resolve Zig's cache directory (`AppDataDirUnavailable`), so explicit `--cache-dir` and `--global-cache-dir` guest flags were used.

Inspecting `crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs` (read-only, untouched for file disjointness) showed one concrete gap outside `al-runtime`: `hle_nt_query_attributes_file` (`cli_batch7_ext.rs:3570-3624`) ignores `oa.root_directory` when non-null and resolves only `oa.object_name`. Together with `NtCreateFile` / `NtQueryVolumeInformationFile` in `crates/al-hle/src/win64_os_ext/uv_ext.rs` and `GetFinalPathNameByHandleW` in `crates/al-hle/src/win64_os_ext/godot_batch3.rs`, the remaining `-lntdll` import library lookup blocker sits in `crates/al-hle/`, outside this branch's `al-runtime`-only scope.

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-runtime --lib -q`: PASS (`239 passed; 0 failed; 2 ignored`, `16.21s`)
  - `cargo run -p xtask -- policy`: PASS (`1195` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
  - `cargo build --bin al-run -j 2`: PASS (used for live `ruff.exe` and `zig.exe` runs; final clippy change only simplified the `filetime_100ns_to_system_time` range check identically)
