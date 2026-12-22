# Entry #606: Implement `SetFileInformationByHandle` Rename & `NtSetInformationFile` Position, Run Prebuilt `zig.exe build-exe` End-to-End

**Date:** 2026-12-22
**Branch:** `entry606-m12-setfileinfo-rename-position-and-zig-build-exe`
**Milestone:** M12 (App Compatibility)

## Summary

Entry #602 pushed unmodified prebuilt Win64 `zig.exe` 0.17.1 past `add_win.obj` and into `compiler_rt`, leaving three exact blockers:

1. `kernel32!SetFileInformationByHandle` classes `3` (`FileRenameInfo`) and `22` (`FileRenameInfoEx`) hit a no-op stub in `crates/al-runtime/src/linux64_exec.rs`, leaving LLVM's `compiler_rt.lib.temp-archive-*.a` and `libcompiler_rt.a.temp-archive-*.a` unrenamed.
2. `hello_linux` started with zero bytes at offset `0` (`0x0000..0x15fa`) because Zig 0.17.1's `std/Io/Threaded.zig` (`fileSeekTo` and `fileSeekBy`) calls `ntdll!NtSetInformationFile` with `FilePositionInformation` (class `14`), which fell through to `_ => NTSTATUS_SUCCESS` in `crates/al-hle/src/win64_os_ext/uv_ext.rs` without moving `al-runtime`'s handle cursor.
3. Win64 `zig.exe build-exe` reported `error(link): DLL import library for -lntdll not found` (`DllImportLibraryNotFound`) even for a minimal `-fentry=_start -fno-compiler-rt` program (`exit0.zig`).

Keeping all edits strictly inside `crates/al-runtime/src/linux64_exec.rs` and `crates/al-runtime/src/linux64_exec/tests.rs` (zero edits to `crates/al-hle/`, `symbol_table.rs`, or `Cargo.*`):

- **Unmodified Win64 `zig.exe 0.17.1` compiled, linked, and emitted a working 12 MB statically linked Linux ELF binary (`hello_linux`, `12,542,938` bytes)** with `exit_code=0`, `hle_errors=0`, `18,826,871` HLE calls, `wall=52093.46ms`. Running `./hello_linux` on Linux exited `0` and printed `hello from zig`.
- **Both `compiler_rt` archives renamed cleanly** with no leftover `.temp-archive-*.a` files: `libcompiler_rt.a` (`1,919,146` bytes) for `x86_64-linux-musl` and `compiler_rt.lib` (`1,207,590` bytes) for Win64.

## What Changed and Why

### `crates/al-runtime/src/linux64_exec.rs`

- Added Win32/NT constants for rename, disposition, and file position (`ERROR_NOT_SAME_DEVICE`, `ERROR_DIR_NOT_EMPTY`, `STATUS_INFO_LENGTH_MISMATCH_NT`, `STATUS_ACCESS_DENIED_NT`, `STATUS_OBJECT_NAME_COLLISION_NT`, `STATUS_OBJECT_PATH_NOT_FOUND_NT`, `STATUS_FILE_IS_A_DIRECTORY_NT`, `STATUS_DIRECTORY_NOT_EMPTY_NT`, `FILE_INFO_RENAME`, `FILE_INFO_DISPOSITION`, `FILE_INFO_DISPOSITION_EX`, `FILE_INFO_RENAME_EX`, `NT_FILE_RENAME_INFORMATION`, `NT_FILE_POSITION_INFORMATION`, `NT_FILE_RENAME_INFORMATION_EX`).
- Extended `io_err_to_win32` with Linux `raw_os_error` mappings for `EXDEV` (`18`), `ENOTDIR` (`20`), `EISDIR` (`21`), and `ENOTEMPTY` (`39`), and added `win32_err_to_ntstatus`.
- Added shared sandbox-safe rename helpers (`has_parent_or_trailing_dot_escape`, `resolve_relative_rename_target`, `parse_file_rename_info`, `rename_open_file_handle`):
  - Validates the 20-byte header, unaligned `FileNameLength` bounds, even byte length, and rejects embedded NUL bytes.
  - Resolves `RootDirectory != 0` handles before locking the source handle to avoid mutex deadlocks, rejects drive prefixes, colon segments, leading separators, `..`, and trailing-space dot segments (`.. `), and checks canonical parent containment.
  - Resolves `RootDirectory == 0` targets through `resolve_linux_path` after rejecting parent traversal escapes.
  - Treats self-rename as a no-op, enforces `ReplaceIfExists` / `FILE_RENAME_FLAG_REPLACE_IF_EXISTS` (`0x1`), rejects file/directory mismatches and non-empty directory overwrites (`ERROR_DIR_NOT_EMPTY`), and updates `guard.host_path` after `fs::rename`.
- Wired `hle_set_file_information_by_handle` for classes `3` (`FileRenameInfo`) and `22` (`FileRenameInfoEx`), and fixed class `21` (`FileDispositionInfoEx`) to require `buf_size >= 4` and check the `DELETE` bit (`0x1`) rather than treating any non-zero first byte (like `POSIX_SEMANTICS = 0x2`) as delete-on-close.
- Updated `hle_close_handle` to call `fs::remove_dir` for directories when `delete_on_close` is set on the last handle reference.
- Added `resolve_linux_hle_target` (used at all three `hle_target_addr_for` call sites in `linux64_exec.rs`) to route `ntdll.dll!NtSetInformationFile` to a local `hle_nt_set_information_file` wrapper that:
  - Implements `FilePositionInformation` (class `14`): validates buffer length (`STATUS_INFO_LENGTH_MISMATCH_NT`) and non-negative offset (`STATUS_INVALID_PARAMETER_NT`), seeks `guard.file`, updates `guard.cursor`, and writes `IO_STATUS_BLOCK`.
  - Handles `FileRenameInformation` (class `10`) and `FileRenameInformationEx` (class `65`) for runtime handles in `env.files` so `guard.host_path` stays in sync with disk.
  - Forwards all other classes (including disposition `13`/`64`) and unknown handles directly to `al_hle::win64_os_ext::uv_ext::hle_nt_set_information_file`.

### `crates/al-runtime/src/linux64_exec/tests.rs`

- Added `entry606_set_file_info_rename_and_disposition`: covers class `3`/`22` renames, collision rejection, `ReplaceIfExists` and Zig flags (`0x42`/`0x43`), self-rename, `RootDirectory` handle-relative targets, `..` and `.. ` escape rejections, missing parent, short buffer, file-over-dir mismatch, non-empty dir overwrite rejection, class `21` `DELETE` bit checking (`0x2` vs `0x3`), and class `4` empty directory deletion on close.
- Added `entry606_nt_set_information_file_position_and_rename`: confirms `resolve_linux_hle_target` routing, writes at offset `16` then seeks to `0` via class `14` to overwrite the ELF header cleanly, validates negative offset and short buffer rejection, and renames via class `65`.

## Live Prebuilt `zig.exe` 0.17.1 Results (`w86_606`)

Reused `zig.exe` 0.17.1 from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w84_597/` with outputs under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w86_606/live/`.

| Command | Result | Key Details |
| :--- | :--- | :--- |
| `zig.exe build-exe hello.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -target x86_64-linux-musl -O Debug --name hello_linux` | PASS (`exit_code=0`) | `18,826,871` HLE calls, `hle_errors=0`, `wall=52093.46ms`; `libcompiler_rt.a` (`1,919,146` B) cleanly renamed; `hello_linux` (`12,542,938` B, statically linked x86-64 ELF) |
| `./hello_linux` (executed directly on Linux) | PASS (`exit_code=0`) | Printed `hello from zig` |
| `zig.exe build-exe hello.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -O Debug` | Blocked at LLD (`exit_code=1`) | `22,423,447` HLE calls, `hle_errors=0`, `wall=50674.82ms`; `compiler_rt.lib` (`1,207,590` B) cleanly renamed; still stops with `error(link): DLL import library for -lntdll not found` (`DllImportLibraryNotFound`) |
| `zig.exe build-exe exit0.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -O Debug -fentry=_start -fno-compiler-rt` | Blocked at LLD (`exit_code=1`) | `4,382,414` HLE calls, `hle_errors=0`, `wall=19680.12ms`; same `DllImportLibraryNotFound` for `-lntdll` |

## Remaining Win64 `-lntdll` Investigation

Tracing `exit0.zig` with `--trace-out` showed `SetFileInformationByHandle` is never called (`0` calls), while `ntdll.dll!NtCreateFile` (`1,140`), `NtLockFile` (`1,120`), `NtUnlockFile` (`560`), `NtQueryInformationFile` (`560`), `NtQueryVolumeInformationFile` (`565`), `NtSetInformationFile` (`563`), `NtQueryAttributesFile` (`6`), `NtQueryDirectoryFile` (`2`), and `kernel32.dll!GetFinalPathNameByHandleW` (`2`) are all called with `hle_errors=0`.

Running the same `exit0.zig` command on host Windows generated both `zig-global-cache/o/872625d7a445d8ebdb420ae4015aa3e8/kernel32.lib` (`376,510` B) and `zig-global-cache/o/0ea1d1fde322198da5c72969831370ec/ntdll.lib` (`545,270` B) from `libc\mingw\lib-common\{kernel32,ntdll}.def.in` and recorded their cache manifests under `zig-global-cache/h/`. Under `al-run`, neither manifest nor `o/.../ntdll.lib` is created even with `compiler_rt.lib` fixed and even when pre-seeding `win_ref/zig-global-cache`. Because `T:\lib\libc\mingw\lib-common\ntdll.def.in` is present and `hello_linux` successfully reads `T:\lib`, the remaining gap sits in the `al-hle` file/directory lookup path used when Zig searches for `libc\mingw\lib-common\.def.in` (outside this pass's `al-runtime`-only file scope).

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: PASS (`1 passed; 0 failed`, `0.04s`).
  - `cargo test -p al-runtime --lib -j 2 entry606_`: PASS (`2 passed; 0 failed`, `0.11s`).
  - `cargo run -p xtask -- policy`: PASS (`1187` files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated).
