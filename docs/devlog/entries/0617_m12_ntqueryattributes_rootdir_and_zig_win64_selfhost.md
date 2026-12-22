# Entry #617: M12 Fix `NtQueryAttributesFile` `RootDirectory` and Advance Win64 `zig.exe` Through Import-Library Generation

**Date:** 2026-12-22
**Branch:** `entry617-m12-ntqueryattributes-rootdir-and-zig-win64-selfhost`
**Milestone:** M12 (App Compatibility)

## Summary

Entry #612 showed that unmodified Win64 `zig.exe 0.17.1` compiling `-target x86_64-windows-gnu` built `compiler_rt.lib` cleanly but stopped in LLD with `error(link): DLL import library for -lntdll not found` (`DllImportLibraryNotFound`). The root cause in `crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs` was that `hle_nt_query_attributes_file` ignored `ObjectAttributes.root_directory` whenever it was non-null.

This change wires `oa.root_directory != 0` through `uv_ext`'s existing handle-path resolution and sandboxed relative-path helper. With that single fix, `zig.exe` finds `lib/libc/mingw/lib-common/ntdll.def.in`, builds both `ntdll.lib` and `kernel32.lib`, compiles `hello_win.obj` cleanly, and even emits a working native Linux `hello_linux` executable. On the default `-target x86_64-windows-gnu` path, Zig now advances past `DllImportLibraryNotFound` and stops at the next boundary: spawning itself via `CreateProcessW` to invoke LLD (`UnableToSpawnSelf`).

## Root Cause and Changes

1. **`crates/al-hle/src/win64_os_ext/uv_ext.rs`:**
   - Widened `UvExtState::resolve_handle_host_path`, `io_err_to_ntstatus`, and `resolve_relative_under_dir` from private to `pub(super)` so `cli_batch7_ext.rs` reuses the exact same handle lookup, traversal rejection, and NTSTATUS mapping as `NtCreateFile`.
2. **`crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs`:**
   - Updated `hle_nt_query_attributes_file` to handle `oa.root_directory != 0`:
     - Resolves `base_dir` via `default_os_ext().uv_ext.resolve_handle_host_path(oa.root_directory)` (returning `NTSTATUS_INVALID_HANDLE` for unknown or non-file/dir handles).
     - Joins `oa.object_name` with `resolve_relative_under_dir(&base_dir, &raw)` (rejecting `..`, leading `/` or `\`, drive prefixes, and NUL bytes with `STATUS_ACCESS_DENIED` or `NTSTATUS_INVALID_PARAMETER`).
     - Queries attributes via `hooks.get_file_attributes_ex_w` when runtime hooks are active, or `std::fs::metadata(&joined)` with `io_err_to_ntstatus` in fallback mode (works on both Linux and Windows with `FallbackHandle::Dir`).
   - Preserved existing `oa.root_directory == 0` behavior through `strip_nt_or_dos_prefix`, runtime hooks, or `attached_vfs`.
   - Added unit test `nt_query_attributes_file_respects_root_directory_and_sandbox` holding `lock_global_os_ext_for_test()`. It covers relative files, relative subdirectories, nested backslash paths, empty object names (querying the directory handle itself), missing files (`STATUS_OBJECT_NAME_NOT_FOUND`), missing parent directories (`STATUS_OBJECT_PATH_NOT_FOUND`), traversal and absolute-path rejections (`STATUS_ACCESS_DENIED`), invalid root handles (`NTSTATUS_INVALID_HANDLE`), and `root_directory == 0` VFS lookup.

## Sibling Checks (Read-Only)

- `GetFinalPathNameByHandleW` (`crates/al-hle/src/win64_os_ext/godot_batch3.rs`): resolves open handles via runtime hooks or `VfsRouter` and formats DOS/GUID/NT/none paths cleanly; no edit required for Zig's lookup.
- `NtQueryVolumeInformationFile` (`crates/al-hle/src/win64_os_ext/ucrt_cli_ext.rs`): outside this branch's file list; already returns valid sandboxed volume, size, device, and NTFS attribute records.

## Live End-to-End Verification (`zig.exe 0.17.1`)

All outputs were written under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w89_617/`.

| Command | Result | Details |
| :--- | :--- | :--- |
| `zig.exe build-exe hello.zig -target x86_64-windows-gnu -femit-bin=hello_win.exe --cache-dir zig-cache --global-cache-dir zig-global-cache` | Advanced past `-lntdll` (`exit_code=1`) | Generated `compiler_rt.lib` (1,206,038 B), `compiler_rt_zcu.obj` (1,165,637 B), `ntdll.lib` (545,270 B), and `kernel32.lib` (376,510 B); `21,738,251` HLE calls, `hle_errors=0`, `wx_violations=0`, `wall=50170.25ms`. Now stops at `error(link): failed to evaluate LLD 't:\zig.exe': failed to spawn: FileNotFound` (`UnableToSpawnSelf`). |
| `zig.exe build-obj hello.zig -target x86_64-windows-gnu -femit-bin=hello_win.obj ...` | PASS (`exit_code=0`) | Emitted `hello_win.obj` (4.3 MB x86-64 COFF object, 14 sections, 4,400 symbols); `3,970,442` HLE calls, `hle_errors=0`, `wall=20452.27ms`. |
| `zig.exe build-exe hello.zig -target x86_64-linux-musl -femit-bin=hello_linux ...` | PASS (`exit_code=0`) | Emitted `hello_linux` (12 MB statically linked x86-64 Linux ELF); `18,825,988` HLE calls, `hle_errors=0`, `wall=54417.41ms`. Running `./hello_linux` directly on Linux printed `hello from zig win64`. |
| `zig.exe build-exe hello.zig -target x86_64-windows-gnu -fno-lld ...` | Timeout (`exit_code=124`, 300s) | Produced an incomplete 4.3 MB PE32+ skeleton without `AddressOfEntryPoint`. |
| `zig.exe build-exe hello.zig -target x86_64-windows-gnu -fno-lld -OReleaseSmall ...` | Timeout (`exit_code=124`, 300s) | Produced an incomplete 1.3 MB PE32+ skeleton (empty `.text` and `.data` sections, no `AddressOfEntryPoint`). |

### Remaining Blocker for Default Win64 LLD Link

`objdump -p` on `zig.exe` confirms it imports `CreateProcessW` (plus `GetFinalPathNameByHandleW`, `GetModuleFileNameW`, `NtQueryAttributesFile`, and `NtQueryVolumeInformationFile`). Non-ConPTY `CreateProcessW` lives in `crates/al-hle/src/win64_os_ext/bgfx_wgpu_100.rs` (outside this branch's file scope), where `sandbox_create_process_denied` returns `0` with `ERROR_ACCESS_DENIED` because general Win64 child-PE spawning is not wired up in `al-runtime`. That is why default LLD linking fails with `UnableToSpawnSelf` on `'t:\zig.exe'`.

## Verification

- **Windows** (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings)
  - `cargo test -p al-hle --lib uv_ext -q`: PASS (`8 passed; 0 failed`, `0.04s`)
  - `cargo test -p al-hle --lib cli_batch7_ext -q`: PASS (`3 passed; 0 failed`, `0.01s`)
- **WSL** (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings)
  - `cargo test -p al-hle --lib -q`: PASS (`1063 passed; 0 failed; 1 ignored`, `11.57s`)
  - `cargo run -p xtask -- policy`: PASS (`1204` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (verified before commit)
