# Entry #717: M12 Fix `ERROR_PATH_NOT_FOUND` (`cmake -E tar xf`) and Advance Win32 Desktop GUI Bring-Up (`PuTTY 0.85` and `CactusViewer v2.3.0`)

**Date:** 2026-12-23
**Branch:** `entry717-m12-win32-error-path-not-found-and-desktop-gui-bringup`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed the real Win32 `ERROR_PATH_NOT_FOUND` (`3`) vs `ERROR_FILE_NOT_FOUND` (`2`) runtime bug surfaced by `cmake.exe -E tar xf` in Entry #712, fixed `FindFirstFileW` drive-root handling (`\\?\D:`) needed by `libarchive`'s recursive directory creation, and fixed three real Win32 desktop GUI bugs in `crates/al-runtime/src/linux64_exec.rs` uncovered while probing unmodified `PuTTY 0.85` and `CactusViewer v2.3.0`. Zero new external crates were added, and edits stayed strictly scoped to `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/os_ext_hooks.rs`, and `crates/al-runtime/src/linux64_exec/tests.rs`.

## What Was Fixed

### 1. Path-Aware `ERROR_PATH_NOT_FOUND` (`3`) vs `ERROR_FILE_NOT_FOUND` (`2`) and Drive-Root `FindFirstFileW`
- **Root cause 1 (`io_err_to_win32`):** Previously, `io_err_to_win32` mapped every `std::io::ErrorKind::NotFound` to `ERROR_FILE_NOT_FOUND` (`2`). On Windows, when an operation targets `a\b\c.txt` and the parent directory `a\b` does not exist, Win32 returns `ERROR_PATH_NOT_FOUND` (`3`) instead of `ERROR_FILE_NOT_FOUND` (`2`). `cmake.exe`'s bundled `libarchive` specifically checks for `ERROR_PATH_NOT_FOUND` (`3`) to know it must create missing parent directories before retrying file creation.
- **Root cause 2 (`FindFirstFileW` on `\\?\D:`):** Once `CreateFileW` returned `ERROR_PATH_NOT_FOUND` (`3`), `libarchive` walked up the path via `FindFirstFileW` (`\\?\D:\\fixtures\cmake` -> `\\?\D:\\fixtures` -> `\\?\D:`). Because `enumerate_pattern_entries` naively split `//?/D:` on the last `/`, it tried to resolve `//?` as the directory, failed with `ERROR_PATH_NOT_FOUND`, and caused `libarchive` to recurse past the drive root and call `CreateDirectoryW("\\\\?\\\\\\?")`.
- **Fix:**
  - Added `missing_path_win32_error(host_path)` and `io_err_to_win32_for_path(err, host_path)` in `crates/al-runtime/src/linux64_exec.rs` (handling empty relative parents safely) and wired them across `CreateFileW/A/2`, `GetFileAttributesW/A`, `GetFileAttributesExW/A`, `SetFileAttributesW/A`, `GetCompressedFileSizeW`, `FindFirstFileW/A/Ex`, `DeleteFileW/A`, `RemoveDirectoryW/A`, `CreateDirectoryW/A`, `MoveFile*`, `ReplaceFile*`, `SetFileInformationByHandle` rename, and `NtOpenFile` (`STATUS_OBJECT_PATH_NOT_FOUND`).
  - Updated `enumerate_pattern_entries` to recognize bare drive roots (`\\?\D:`, `D:`, `D:\`, `\\?\D:\`) and return a `FILE_ATTRIBUTE_DIRECTORY` entry when the mounted drive root exists.

### 2. Win32 Desktop GUI Fixes for `PuTTY 0.85` and `CactusViewer v2.3.0`
- **`BeginPaint` `PAINTSTRUCT.rcPaint` (`hle_begin_paint`):** Previously zeroed out `rcPaint` (`0, 0, 0, 0`), causing Win32 apps that clip `WM_PAINT` against `ps.rcPaint` (including PuTTY's terminal repaint handler) to skip repainting. Now populates `fErase = 1` and `rcPaint = (0, 0, width, height)` from the live window state.
- **`SetWindowPos` dialog synchronization (`hle_set_window_pos`):** Previously updated `linux_child_windows()` when controls moved or resized, but did not update `linux_dialogs()`. PuTTY dynamically repositions its radio buttons (`&SSH`, `Se&rial`, `O&ther:`) and resizes dialogs via `SetWindowPos`. Now updates both dialog dimensions and dialog control coordinates/sizes in `linux_dialogs()`.
- **Dialog z-order and `SysTreeView32` hierarchy (`paint_linux_dialog`):**
  - Sorted `TabControl` and `GroupBox` controls before foreground controls so sibling controls created before their enclosing `GroupBox` (such as PuTTY's Session panel controls) are never overdrawn.
  - Wired `DialogControlKind::TreeView` in `paint_linux_dialog` to read `linux_treeview_states()` via `format_treeview_lines` (falling back to `query_dlg_list_items`), preserving nested category indentation in dialog `SysTreeView32` controls.

## Live Verification Results

All new outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w114_717/`.

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cmake.exe -E tar xf bundle.tar` (brand-new empty output dir, no pre-created subdirs) | `0` (`ExitProcess`) | `4,990` / `0` | `0` | `666.24 ms` | Created `fixtures/cmake/` automatically and extracted `sample.json` and `script.cmake` with 100% byte-exact SHA-256 parity |
| `putty.exe` (`PuTTY 0.85`, headless GUI startup + capture) | `0` (`ExitProcess`) | `12,594` / `0` | `0` | `477.89 ms` | Rendered `PuTTY Configuration` dialog (`531x540`, `non_zero=true`, `non_uniform=true`) and `PuTTY` terminal window (`641x385`, `non_black_px=128`, green cursor block verified via visual inspection) |
| `CactusViewer.exe pattern_256.png` (`v2.3.0`, headless D3D11 + llvmpipe, `--max-frames 3`) | `0` (`ExitProcess`) | `6,642` / `0` | `0` | `527.59 ms` | Compiled 6 PSOs, presented 4 frames (`700x700`, `non_black_px=490,000`), rendered checkerboard background and bottom status bar (`1 / 1  256 x 256  1:1 = 1.000 - zoom: 78%`). Visual inspection shows the center `256x256` image quad renders as a dark blue square (D3D11/WIC texture upload lives in `crates/al-hle/` / `crates/al-rhi/`, out of scope for this worktree) |

### SHA-256 Parity (`cmake.exe -E tar xf`)
- `fixtures/cmake/sample.json`: `d3bf2223fdc0ed46d2d2974f921c3b91d1370746a9c0028eeb38b40912f6bb89` (exact match with `w112_712/fixtures/cmake/sample.json`)
- `fixtures/cmake/script.cmake`: `723f428df643edc0495d9f816d72e076e5ddd4a3d9aaaa0f9e76d1158e6bed7e` (exact match with `w112_712/fixtures/cmake/script.cmake`)
- `putty/putty_final.png` (`641x385`): `e55cf8174e248cabcbbfec811b8db70357de0fc00bbbf17394643e90f7355099`
- `cactus/cactus_final.png` (`700x700`): `eef68fc138298c882c69bbf5413ad88a5739b09329ac336e621e2f4eb81a12ba`

## Unit Tests Added

Added three targeted tests in `crates/al-runtime/src/linux64_exec/tests.rs`:
- `entry717_io_err_to_win32_for_path_distinguishes_file_vs_path_not_found`
- `entry717_win32_file_apis_report_error_path_not_found_and_drive_root_find_first`
- `entry717_begin_paint_populates_rc_paint_and_set_window_pos_updates_dialog_controls`

## Verification

- `crates/al-runtime/src/linux64_exec.rs` size: `891,892` B (`< 950,000` B cap).
- Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed.
  - `cargo run -p xtask -- policy`: passed.
  - `cargo run -p xtask -- devlog-check`: passed.
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-runtime -j 2 --lib entry717 -- --test-threads=1`: `3 passed; 0 failed`.
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: `1 passed; 0 failed`.
  - `cargo run -p xtask -- policy`: passed.
  - `cargo run -p xtask -- devlog-check`: passed.
