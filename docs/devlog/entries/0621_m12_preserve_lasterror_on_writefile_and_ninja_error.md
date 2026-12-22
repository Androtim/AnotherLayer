# Entry #621: M12 Preserve Win32 `LastError` Across Successful File and Console I/O

**Date:** 2026-12-22
**Branch:** `entry621-m12-preserve-lasterror-on-writefile-and-ninja-error`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed the Win32 `LastError` bug caught by unmodified `ninja.exe -v` in Entry #619. Previously, several successful I/O handlers in `crates/al-runtime/src/linux64_exec.rs` called `set_last_error(0)`, which wiped out a caller's saved error code. When `ninja.exe` received `ERROR_ACCESS_DENIED` (`5`) from sandboxed `CreateProcessA`, logged a message to `stderr` via `KERNEL32.dll!WriteFile`, and then called `GetLastError()` + `FormatMessageA`, the overwritten `0` caused it to print:

```text
ninja: fatal: CreateProcess: The operation completed successfully.
```

Under real Windows behavior, successful file, pipe, console, seek, and handle-close calls leave the thread's `LastError` untouched (only specific APIs document updating it on success, such as `CreateFile*` and `SetFilePointer` when `lpDistanceToMoveHigh` is non-null).

## Changes

- `crates/al-runtime/src/linux64_exec.rs`:
  - Removed `set_last_error(0)` from success paths in `hle_write_file` (stdout/stderr sentinel, named/anonymous pipe, and host file paths).
  - Removed `set_last_error(0)` from success paths in `hle_read_file` (stdin sentinel, anonymous pipe, named pipe, and host file paths).
  - Removed `set_last_error(0)` from success paths in `hle_set_file_pointer_ex`.
  - Scoped `hle_set_file_pointer` so it clears `LastError` to `0` only when `lpDistanceToMoveHigh` is non-null (required by Windows callers to disambiguate `INVALID_SET_FILE_POINTER` on 64-bit offsets), preserving `LastError` when `lpDistanceToMoveHigh` is null.
  - Removed `set_last_error(0)` from success paths in `hle_close_handle` (files, pipes, toolhelp snapshots, file mappings, IOCP ports, child process/thread handles, and threading/OS-extension handles). Also removed the redundant `set_last_error(if ok { 0 } else { ERROR_INVALID_HANDLE })` immediately before the `if ok` branch.
  - Updated `hle_read_file_ex` so synchronous completion callbacks receive `dwErrorCode = 0` instead of whatever unrelated `LastError` happened to remain set before `ReadFileEx`.
  - Audited `hle_write_console_a`, `hle_write_console_w`, `hle_flush_file_buffers`, `hle_get_std_handle`, and `hle_get_file_type`: none of them modify `LastError` on success.
- `crates/al-runtime/src/linux64_exec/tests.rs`:
  - Added `entry621_preserve_last_error_across_io_success` confirming `ERROR_ACCESS_DENIED` (`5`) survives across `GetStdHandle`, `GetFileType`, `WriteFile` (stdout/stderr/host file/named pipe/anonymous pipe), `ReadFile` (host file/named pipe/anonymous pipe), `ReadFileEx` (while passing `0` to the completion routine), `FlushFileBuffers`, `SetFilePointerEx`, `SetFilePointer` (preserved with null high pointer, cleared with non-null high pointer), `WriteConsoleA`, `WriteConsoleW`, and `CloseHandle`.

## Live Re-Verification (`w90_621`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`) and ran unmodified binaries using logs/fixtures under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w90_621/`:

| Tool & Command | Result | Details |
| :--- | :--- | :--- |
| `ninja.exe -n -v` | PASS (`exit_code=0`) | Planned all 4 steps in dependency order; `hle_calls=592`, `hle_errors=0`, `wx_violations=0`, `wall=229.62ms` |
| `ninja.exe -v` | FIXED (`exit_code=1`, expected) | Printed `ninja: fatal: CreateProcess: Access is denied.` (previously `"The operation completed successfully."`); `hle_calls=489`, `hle_errors=0`, `wx_violations=0`, `wall=216.90ms` |
| `7z.exe a -t7z -m0=lzma2 -mx=5 archive.7z src` | PASS (`exit_code=0`) | Created `67,844` B archive (`Everything is Ok`); `hle_calls=10,355`, `hle_errors=0`, `wall=415.49ms` |
| `7z.exe t archive.7z` | PASS (`exit_code=0`) | `Everything is Ok`; `hle_calls=8,708`, `hle_errors=0`, `wall=299.74ms` |
| `7z.exe x archive.7z -oextracted -y` | PASS (`exit_code=0`) | `diff -qr` confirmed exact byte-for-byte match across all 6 folders/files; `hle_calls=9,521`, `hle_errors=0`, `wall=876.17ms` |
| `ruff.exe check --no-cache sample.py` | PASS (`exit_code=1`, expected lint findings) | Reported all 5 lint errors cleanly; `hle_calls=2,107`, `hle_errors=0`, `wall=656.42ms` |
| `ruff.exe format --no-cache --check sample.py` | PASS (`exit_code=1`, expected diff) | `1 file would be reformatted`; `hle_calls=2,218`, `hle_errors=0`, `wall=677.97ms` |
| `ruff.exe format --no-cache sample_fmt.py` | PASS (`exit_code=0`) | `1 file reformatted`; `hle_calls=2,070`, `hle_errors=0`, `wall=624.60ms` |

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-runtime --lib -q`: PASS (`240 passed; 0 failed; 2 ignored`, `16.54s`)
  - `cargo run -p xtask -- policy`: PASS (`1209` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
