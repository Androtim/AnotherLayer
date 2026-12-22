# Entry 0605: CI Fix for `uv_ext` Windows Directory Handles and Rename/Disposition

## Summary
Fixed two unit test failures on `windows-latest` CI in `crates/al-hle/src/win64_os_ext/uv_ext.rs` where `nt_create_file_directory_flag_creates_dirs_and_enforces_type` and `nt_set_information_file_rename_and_disposition` returned `STATUS_ACCESS_DENIED` (`0xC0000022`). No assertions were weakened or skipped, and no external crates were added.

## Root Causes & Fixes
1. **Opening directories via `OpenOptions::open` on Windows (`FallbackHandle::Dir`):**
   - `std::fs::OpenOptions::open` succeeds on directories on Linux, but fails with `PermissionDenied` (`ERROR_ACCESS_DENIED`, mapped to `STATUS_ACCESS_DENIED`) on Windows.
   - Fix: added `FallbackHandle::Dir(PathBuf)` and stored it directly in `hle_nt_create_file` whenever opening a directory (both for `FILE_DIRECTORY_FILE` and when opening an existing directory without `FILE_NON_DIRECTORY_FILE`). Updated `resolve_handle_host_path`, `oa.root_directory` lookup, and `nt_set_file_rename` path updates to match `FallbackHandle::Dir`.
2. **Held OS file handles blocking rename and delete on Windows (`FallbackHandle::File`):**
   - On Windows, renaming or deleting a file while another handle is open without `FILE_SHARE_DELETE` fails with a sharing violation, and deleting an open file leaves its directory entry in a delete-pending state until all handles close.
   - Fix: added `#[cfg(windows)]` `share_mode(0x7)` (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`) when opening fallback regular files, changed `FallbackHandle::File` to store `Option<File>`, and released any held OS handles matching the target paths on `#[cfg(windows)]` before calling `fs::rename` in `nt_set_file_rename` or `fs::remove_file` in `nt_set_file_disposition`.

## Verification
- **Windows** (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo test -p al-hle --lib uv_ext`: 8 passed, 0 failed in 0.02s.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: zero warnings in `uv_ext.rs` (one pre-existing `clippy::needless_range_loop` error in `crates/al-hle/src/wic_com.rs:554` was left untouched for file disjointness).
- **WSL** (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib uv_ext`: 8 passed, 0 failed in 0.10s.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed.
