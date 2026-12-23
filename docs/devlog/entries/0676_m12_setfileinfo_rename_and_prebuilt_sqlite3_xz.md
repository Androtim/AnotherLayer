# Entry #676: M12 `SetFileAttributesW/A` Cross-Directory Fix for `sd.exe` and Prebuilt `sqlite3.exe` / `xz.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry676-m12-setfileinfo-rename-and-prebuilt-sqlite3-xz`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed the cross-directory `sd.exe v1.1.0` persist failure left open in Entry #673 and live-tested two unmodified official prebuilt Windows x64 C binaries (`sqlite3.exe 3.55.0` and `xz.exe 5.8.5`, zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL. All workloads passed with `exit_code=0`, `hle_errors=0`, and `wx_violations=0`.

### Root Cause of the Entry #673 `sd.exe` Cross-Directory Failure

Entry #673 suspected `SetFileInformationByHandle` (`FileRenameInfo` / `FileRenameInfoEx`) failed with `ERROR_ACCESS_DENIED (5)` on cross-directory runs because `MoveFileExW` never appeared in `sd_fail_trace.json` and `SetFileInformationByHandle` did not record calls in `env.recorder`.

Disassembling `sd.exe v1.1.0` (`objdump -d -M intel`) revealed the actual cause:
1. All 6 `SetFileInformationByHandle` call sites in `sd.exe` are `FileBasicInfo (0)` (`0x140004f29`, `0x140005c24`), `FileAllocationInfo (5)` (`0x140164981`), `FileEndOfFileInfo (6)` (`0x140005ab1`, `0x1401649ab`), and `FileDispositionInfoEx (21)` (`0x14016d8fd`). None use `FileRenameInfo (3)` or `FileRenameInfoEx (22)`.
2. At `0x14014b07c..0x14014b09e`, `tempfile::NamedTempFile::persist` calls `SetFileAttributesW(tmp_path, FILE_ATTRIBUTE_NORMAL)` (`0x80`) right before `MoveFileExW(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING)`. If `SetFileAttributesW` returns `0`, `sd.exe` branches to `0x14014b0b3`, reads `GetLastError()`, skips `MoveFileExW`, and exits with `failed to move file: failed to persist temporary file: Access is denied. (os error 5)`.
3. `crates/al-runtime/src/linux64_exec/symbol_table.rs` already routed `GetFileAttributesW/A`, `GetFileAttributesExW/A`, `DeleteFileW/A`, and `MoveFileW/A/ExW/ExA` through `al-runtime`'s `resolve_linux_path` handlers (which accept both mounted VFS Win32 paths and unmapped host POSIX paths such as `/tmp/...` and `\\?\\mnt\d\...`), while `SetFileAttributesW` and `SetFileAttributesA` fell through to `al-hle` (`godot_kernel32_batch6::set_file_attributes_w` and `cli_batch5_ext::hle_set_file_attributes_a`). Those fallback implementations call `vfs.resolve_guest_path(stripped)` directly and reject any unmapped host POSIX path with `ERROR_ACCESS_DENIED (5)`.

## Runtime Changes (`crates/al-runtime/src/linux64_exec*`)

- Added `set_file_attributes_impl`, `hle_set_file_attributes_w`, and `hle_set_file_attributes_a` in `crates/al-runtime/src/linux64_exec.rs`. Each resolves paths via `resolve_linux_path`, rejects `INVALID_GUEST_HOST_PATH` (parent traversal, UNC paths, unmounted drive letters) with `ERROR_ACCESS_DENIED`, returns `io_err_to_win32` for missing files (`ERROR_FILE_NOT_FOUND`), updates the host readonly permission bit via `fs::set_permissions` only when `perms.readonly() != want_readonly`, and records calls in `env.recorder`.
- Mapped `("kernel32.dll" | "kernelbase.dll", "SetFileAttributesW")` and `("kernel32.dll" | "kernelbase.dll", "SetFileAttributesA")` in `crates/al-runtime/src/linux64_exec/symbol_table.rs`. Both symbols were already listed in `PRE_EMIT_HLE_CATALOG`, so no duplicates were introduced.
- Added `env.recorder.record_hle_call("KERNEL32.dll", "SetFileInformationByHandle", HleCallDisposition::Handled)` in `hle_set_file_information_by_handle` so future traces report those calls explicitly.
- Added unit test `entry676_set_file_attributes_and_posix_rename` in `crates/al-runtime/src/linux64_exec/tests.rs` verifying symbol-table routing, mounted Win32 and unmapped `\\?\\...` POSIX `SetFileAttributesW/A` readonly toggling, `ERROR_FILE_NOT_FOUND` on missing paths, `ERROR_ACCESS_DENIED` on traversal/UNC/unmounted drives, `ERROR_INVALID_PARAMETER` on empty/null inputs, and end-to-end `\\?\\...` `MoveFileExW` and `SetFileInformationByHandle(FileRenameInfoEx)` renames.

## Official Binaries

All downloads, fixtures, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w103_676/` (reusing cached `sd.exe v1.1.0` from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w102_673/`).

- `sqlite-tools.zip` (`sqlite-tools-win-x64-3550000.zip`, `4,676,892` B): `dc37d68b0009281e489531dbd76b078161e5d002a08056ec4f79e6e31542ebfe`
- `xz-5.8.5-windows.zip` (`1,103,678` B): `af1b1e7a2fab7bece9ea8d3d65e8d944de572db079253ed0ce356fa95b2e4264`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `sd.exe` (cached) | `v1.1.0` (reports `1.0.0`) | MIT | `2,290,176` B | `68a3be6e02d688ff8ecaf80ef6473cf2516442f01070a4d1a5eb69daa3db5234` | 5 sections, 7,662 relocs, 1 TLS callback, 4,547 SEH, 105 imports (`hle=16 host=88 unresolved=0`) |
| `sqlite3.exe` | `3.55.0` | Public Domain | `4,392,960` B | `12fcfacba589ec810d824688074c7b5065e0f117378fc5a50a3816a9dc158b18` | 9 sections, 3,676 relocs, 0 TLS, 11,132 SEH, 147 imports (`hle=19 host=126 unresolved=0`; `--inspect`: 1 DLL, 96 hle_impl, 2 stub, 49 native_fwd, 0 unsup) |
| `xz.exe` | `5.8.5` | 0BSD / Public Domain | `275,470` B | `a12a6d835f7a6badc2d67969592fb195b4fca123d727eba596ce89c3a09e1e2f` | 11 sections, 328 relocs, 2 TLS callbacks, 558 SEH, 106 imports (`hle=12 host=94 unresolved=0`; uses sibling `liblzma.dll`) |

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Built `al-run` on WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`) from branch `entry676-m12-setfileinfo-rename-and-prebuilt-sqlite3-xz` (branched from `ba69b72`).

### `sd.exe v1.1.0` Cross-Directory Re-Test (Fixed)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `-F 'foo_bar=42' 'foo_bar=9001'` (CWD `/tmp` -> `/mnt/d/.../sd_from_tmp.txt`) | `0` (`crt_exit`) | `1037` / `0` | `0` | `149.08 ms` | `foo_bar=9001 baz_qux=99`; trace confirms `SetFileAttributesW=1`, `MoveFileExW=1`, `SetFileInformationByHandle=1` |
| `-F 'foo_bar=42' 'foo_bar=9001'` (CWD `/mnt/d/...` -> `/tmp/sd_from_mntd.txt`) | `0` (`crt_exit`) | `1031` / `0` | `0` | `131.45 ms` | `foo_bar=9001 baz_qux=99`; trace confirms `SetFileAttributesW=1`, `MoveFileExW=1`, `SetFileInformationByHandle=1` |

### `sqlite3.exe 3.55.0` (C, Public Domain)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `212` / `0` | `0` | `144.15 ms` | `3.55.0 2026-12-07 14:18:39 c63252be05c68d554991a6c822b67595ea358916c16f2c27d1c611000e56a985 (64-bit)` |
| `test.db '.read setup.sql'` (tables, FK, index, WAL, txn, `JOIN`/`GROUP BY`, `JSON1`, `FTS5`, `PRAGMA integrity_check`) | `0` (`ExitProcess`) | `14269` / `0` | `0` | `289.36 ms` | `WAL=wal`, `Ada\|2\|108\|London`, `Grace\|1\|310\|Arlington`, `FTS5=AnotherLayer Runtime`, `INTEGRITY=ok` (`test.db` = `36,864` B) |
| `test.db '.output dump.sql' .dump` | `0` (`ExitProcess`) | `8090` / `0` | `0` | `259.19 ms` | `dump.sql` (`2,823` B, SHA-256 `0c48e0ee1b70f03dcd06d6d6f269b9557e193d85971e7165d3f38675bc80a020`) |
| `test_reload.db '.dbconfig defensive off' '.read dump.sql'` | `0` (`ExitProcess`) | `7352` / `0` | `0` | `197.16 ms` | Reloaded `sqlite_schema` including `FTS5` virtual table (needed because SQLite 3.55.0 `.dump` emits `PRAGMA writable_schema=ON`) |
| `test_reload.db '.read verify.sql'` | `0` (`ExitProcess`) | `9930` / `0` | `0` | `197.37 ms` | Exact query parity: `Ada\|2\|108\|London`, `Grace\|1\|310\|Arlington`, `FTS5=AnotherLayer Runtime`, `INTEGRITY=ok` |
| `test_reload.db '.output dump_reload.sql' .dump` | `0` (`ExitProcess`) | `7864` / `0` | `0` | `198.83 ms` | Byte-exact match with `dump.sql` (`diff -u` empty, SHA-256 `0c48e0ee1b70f03dcd06d6d6f269b9557e193d85971e7165d3f38675bc80a020`) |

### `xz.exe 5.8.5` (C, 0BSD / Public Domain)

Fixture: deterministic 2 MiB file `payload_2m.bin` (`2,097,152` B, SHA-256 `e69819b6a9017097606c9457de9ece4e01c50d144775415babd42569636c2445`).

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `16` / `0` | `0` | `95.45 ms` | `xz (XZ Utils) 5.8.5` / `liblzma 5.8.5` |
| `-6 -k -f payload_2m.bin` | `0` (`crt_exit`) | `313` / `0` | `0` | `288.62 ms` | `payload_2m.bin.xz` (`15,428` B, SHA-256 `2a3400fe4e2e86a6b026c0df467f3a97a80eec42983bf239d9a2df1c10119608`) |
| `-t payload_2m.bin.xz` | `0` (`crt_exit`) | `52` / `0` | `0` | `109.33 ms` | Stream integrity verified cleanly |
| `-d -f payload_2m_rt.bin.xz` | `0` (`crt_exit`) | `57` / `0` | `0` | `188.75 ms` | `payload_2m_rt.bin` SHA-256 `e69819b6a9017097606c9457de9ece4e01c50d144775415babd42569636c2445` (byte-exact round-trip) |
| Host Linux `xz -t payload_2m.bin.xz` | `0` | - | - | - | `HOST_XZ_OK` (cross-platform stream compatibility confirmed) |

No runtime or HLE blockers were hit for either `sqlite3.exe` or `xz.exe`.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`256 passed; 0 failed; 2 ignored; 15.32s`, including `pre_emit_hle_catalog_has_no_duplicates` and `entry676_set_file_attributes_and_posix_rename`)
  - `cargo build --bin al-run -j 2`: passed
- Policy and devlog checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask.exe policy`: PASS (`1293` files scanned; note `xtask.exe` resolves its own root under `D:\AnotherLayer`)
  - `xtask.exe devlog-check`: PASS (`48` progress/trace files validated)
