# Entry #602: Fix `NtSetInformationFile` Rename & Disposition, Unblock Zig `add_win.obj` & `compiler_rt`

**Date:** 2026-12-22
**Branch:** `entry602-m12-ntsetinformationfile-rename-and-zig-build-exe`
**Milestone:** M12 (App Compatibility)

## Summary

Entry #597 showed that unmodified 182 MB prebuilt Win64 `zig.exe` 0.17.1 could emit valid COFF and ELF objects, but two `ntdll!NtSetInformationFile` gaps blocked renames and `compiler_rt` caching:

1. `zig.exe build-obj add.zig ... --name add_win` left its temp COFF file (`4c8bc72bf5227fe6`) unrenamed instead of producing `add_win.obj`.
2. `zig.exe build-exe hello.zig` failed after `1,773,714` HLE calls because `zig-global-cache\o\0ffd64ff8958ea592a56432fe878daad\compiler_rt_zcu.obj` was missing.

Reading Zig 0.17.1's `lib/std/Io/Threaded.zig` confirmed it calls `NtSetInformationFile` with `FileRenameInformationEx` (class `65`, flags `REPLACE_IF_EXISTS | POSIX_SEMANTICS | IGNORE_READONLY_ATTRIBUTE`) falling back to `FileRenameInformation` (class `10`), and `FileDispositionInformationEx` (class `64`) falling back to `FileDispositionInformation` (class `13`). On our codebase, `NtSetInformationFile` was a no-op stub returning `STATUS_SUCCESS` in `crates/al-hle/src/win64_os_ext/cli_batch5_ext.rs` (checked before `uv_ext` in `mod.rs`), so Zig believed every rename succeeded without moving any file.

After implementing sandbox-safe rename and disposition handling in `uv_ext.rs` and forwarding `cli_batch5_ext::hle_nt_set_information_file` to it:

- **`zig.exe build-obj add.zig ... --name add_win`** exited `0` (`4,040,715` HLE calls, `hle_errors=0`, `39.39s`) and cleanly renamed its output to `add_win.obj` (`4,510,630` bytes, valid x86-64 COFF object, `9 sections, 4,350 symbols`, byte-identical to Entry #597's orphaned `4c8bc72bf5227fe6` temp file) with no leftover temp file.
- **`zig.exe build-exe hello.zig`** advanced **12.6x further** (`1,773,714` to `22,423,706` HLE calls, `hle_errors=0`, `78.34s`), created `zig-global-cache/o/0ffd64ff8958ea592a56432fe878daad/compiler_rt_zcu.obj` (`1,167,190` bytes) and `compiler_rt.lib.temp-archive-8db1c5d.a` (`1,207,590` bytes, valid `!<arch>` archive), and moved past `compiler_rt` into LLD linking.

## What Changed and Why

### `crates/al-hle/src/win64_os_ext/uv_ext.rs`

- Added `FILE_RENAME_INFORMATION_CLASS` (`10`), `FILE_DISPOSITION_INFORMATION_CLASS` (`13`), `FILE_DISPOSITION_INFORMATION_EX_CLASS` (`64`), `FILE_RENAME_INFORMATION_EX_CLASS` (`65`), `STATUS_INFO_LENGTH_MISMATCH_NT` (`0xC000_0004`), `STATUS_DIRECTORY_NOT_EMPTY_NT` (`0xC000_0101`), `FILE_RENAME_REPLACE_IF_EXISTS`, and `FILE_DISPOSITION_DELETE`.
- Added `UvExtState::resolve_handle_host_path` (using existing `hooks.file_lock_key` for runtime handles and `FallbackHandle::File` for standalone tests), `has_parent_traversal`, and `io_err_to_ntstatus` (including Rust 1.80-compatible `raw_os_error` mappings for `ENOTDIR`, `EISDIR`, and `ENOTEMPTY`).
- Tightened `resolve_relative_under_dir` to match `vfs.rs` checks against trailing-space dot segments like `.. `.
- Implemented `nt_set_file_rename` supporting both `FileRenameInformation` (`10`) and `FileRenameInformationEx` (`65`):
  - Validates minimum 24-byte header length, aligned/bounded UTF-16LE `FileName` length (read unaligned to avoid alignment faults), and rejects embedded NUL bytes.
  - Supports `RootDirectory != 0` handle-relative targets via `resolve_relative_under_dir` with canonical parent containment verification, and `root_directory == 0` NT `\??\` or sandbox paths via `strip_nt_or_dos_prefix` and `resolve_sandbox_path`.
  - Rejects `..` escapes, drive prefixes under `RootDirectory`, invalid handles, missing parents, file-over-directory or directory-over-file mismatches, non-empty directory overwrites (`STATUS_DIRECTORY_NOT_EMPTY`), and collisions when `ReplaceIfExists` is clear (`STATUS_OBJECT_NAME_COLLISION`).
  - Treats self-rename as a no-op returning `STATUS_SUCCESS`, updates stored `FallbackHandle::File` paths after rename, and handles both files and directories.
- Implemented `nt_set_file_disposition` supporting both `FileDispositionInformation` (`13`) and `FileDispositionInformationEx` (`64`), deleting files and empty directories immediately on POSIX and returning `STATUS_DIRECTORY_NOT_EMPTY` for non-empty directories.
- Implemented `hle_nt_set_information_file` dispatching classes `10`, `13`, `64`, and `65` and writing `IO_STATUS_BLOCK`.
- Added unit test `nt_set_information_file_rename_and_disposition` holding `crate::win64_os_ext::lock_global_os_ext_for_test()`, covering class `10`/`65` renames, `cli_batch5_ext` forwarding, `RootDirectory` handle-relative renames, `ReplaceIfExists` and Zig's `0x42`/`0x43` flags, self-rename, directory renames, file/dir mismatches, non-empty dir rejection, sandbox escape rejections, and class `13`/`64` disposition.

### `crates/al-hle/src/win64_os_ext/cli_batch5_ext.rs`

- Because `ntdll!NtSetInformationFile` is defined and dispatched in `cli_batch5_ext.rs` (checked ahead of `uv_ext` in `mod.rs`), replaced the no-op stub body in `hle_nt_set_information_file` with a direct forwarding call to `super::uv_ext::hle_nt_set_information_file`.
- `crates/al-hle/src/vfs.rs` needed no edits because `resolve_guest_path` already resolves non-existent destination paths safely.

## Live Prebuilt `zig.exe` 0.17.1 Results (`w85_602`)

Reused `zig.exe` 0.17.1 from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w84_597/` with outputs under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w85_602/`.

| Command | Result | Key Details |
| :--- | :--- | :--- |
| `zig.exe build-obj add.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -O Debug --name add_win` | PASS (`exit_code=0`) | `4,040,715` HLE calls, `hle_errors=0`, `wall=39392.95ms`; `add_win.obj` (`4,510,630` B, COFF 9 sections, 4,350 symbols) cleanly renamed, byte-identical to Entry #597's `4c8bc72bf5227fe6` |
| `zig.exe build-exe hello.zig --zig-lib-dir T:\lib --cache-dir zig-cache --global-cache-dir zig-global-cache -O Debug` | Blocked at LLD (`exit_code=1`) | `22,423,706` HLE calls (`12.6x` past Entry #597), `hle_errors=0`, `wall=78337.66ms`; emitted `compiler_rt_zcu.obj` (`1,167,190` B) and `compiler_rt.lib.temp-archive-8db1c5d.a` (`1,207,590` B, valid `!<arch>` archive), then failed with `error(link): DLL import library for -lntdll not found` (`DllImportLibraryNotFound`) |
| `zig.exe build-exe hello.zig ... -target x86_64-windows-gnu -O Debug --name hello_gnu` | Blocked at LLD (`exit_code=1`) | Same `DllImportLibraryNotFound` for `-lntdll` (`21,731,964` HLE calls, `hle_errors=0`, `wall=79481.67ms`) |
| `zig.exe build-exe exit0.zig ... -O Debug -fentry=_start -fno-compiler-rt` | Blocked at LLD (`exit_code=1`) | Same `DllImportLibraryNotFound` for `-lntdll` (`4,381,554` HLE calls, `hle_errors=0`, `wall=18844.61ms`) |
| `zig.exe build-exe hello.zig ... -target x86_64-linux-musl -O Debug --name hello_linux` | Blocked (`exit_code=1`) | `18,767,855` HLE calls, `hle_errors=0`, `wall=75905.42ms`; `libcompiler_rt.a.temp-archive-ffde7e0.a` (`1,919,130` B, valid `!<arch>` archive) was not renamed to `libcompiler_rt.a`, and `hello_linux` started with zero bytes at offset 0 |

## Remaining Blockers (Outside This Pass's Scope)

1. **`kernel32!SetFileInformationByHandle` in `crates/al-runtime/src/linux64_exec.rs`:** `info_class` `3` (`FileRenameInfo`) and `22` (`FileRenameInfoEx`) fall through to the `_ => { set_last_error(0); 1 }` no-op stub, leaving LLVM's `compiler_rt.lib.temp-archive-*.a` and `libcompiler_rt.a.temp-archive-*.a` unrenamed.
2. **Win64 LLD `-lntdll` import library lookup:** even with `-fno-compiler-rt`, Win64 `build-exe` stops with `error(link): DLL import library for -lntdll not found` (`DllImportLibraryNotFound`).
3. **Linux ELF output zero-filled header:** `hello_linux` started with zero bytes at offset 0, matching Zig's `NtSetInformationFile(FilePositionInformation = 14)` calls having no handle-seek hook into `al-runtime`'s `env.files`.

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (`50.13s`).
  - `cargo test -p al-hle --lib nt_set_information_file -j 2`: PASS (`1 passed; 0 failed`, `0.10s`).
  - `cargo test -p al-hle --lib -q`: PASS (`1057 passed; 0 failed; 1 ignored`, `11.43s`).
  - `cargo run -p xtask -- policy`: PASS (`1182` files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated).
