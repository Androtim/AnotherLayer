# Entry #631: M12 Multi-Process `ninja.exe` Build Pipeline and Named-Pipe IOCP Hardening

**Date:** 2026-12-22
**Branch:** `entry631-m12-ninja-multiprocess-build-pipeline-and-createprocess-hardening`
**Milestone:** M12 (App Compatibility)

## Summary

Ran an end-to-end multi-process Win64 build pipeline under `al-run --exec` using unmodified prebuilt `ninja.exe` (`-v -j2`) spawning unmodified Win64 `typst.exe`, `zstd.exe`, `ruff.exe`, and `7z.exe` (with `7z.dll`) via Entry #624's sandboxed `CreateProcessA`/`W`. Diagnosing the live `ninja.exe` runs uncovered four general named-pipe and IOCP bugs in `crates/al-runtime/src/linux64_exec.rs` that blocked Ninja's overlapped subprocess I/O loop. Fixing them enabled the full 6-step parallel (`-j2`) DAG to pass with `exit_code=0`, no-op incremental rebuilds to print `ninja: no work to do.` with zero child spawns, dirty-input rebuilds to re-run only downstream affected steps, `ruff.exe format --diff` via Ninja to exit `0`, and sandbox escape attempts (`cmd.exe /c echo hi`, `..\outside.exe`) to stay strictly denied with `ERROR_ACCESS_DENIED`.

## Root Causes and Fixes

All runtime changes are isolated to `crates/al-runtime/src/linux64_exec.rs` (with regression coverage in `crates/al-runtime/src/linux64_exec/tests.rs`):

1. **Overlapped `ConnectNamedPipe` IOCP completion (`hle_connect_named_pipe`):**
   - Ninja's Windows subprocess runner calls `CreateNamedPipeA` + `CreateIoCompletionPort` + overlapped `ConnectNamedPipe`, opens the client write handle via `CreateFileA`, spawns the child, and blocks in `GetQueuedCompletionStatus` waiting for `ConnectNamedPipe`'s completion packet before issuing `ReadFile`.
   - Previously, `create_file_common_with_flags` only called `mark_pipe_connected`, leaving overlapped `ConnectNamedPipe` callers blocked indefinitely in `GetQueuedCompletionStatus`.
   - Added `client_connected` and `pending_connects` to `LinuxPipeState`, routed `kernel32.dll`/`kernelbase.dll` `ConnectNamedPipe` in `resolve_linux_hle_target` to `hle_connect_named_pipe`, drained pending overlapped connects when clients open via `create_file_common_with_flags` or `hle_nt_open_file`, and cleared them on `DisconnectNamedPipe` / `CloseHandle`.
2. **Named-pipe writer tracking, EOF (`ERROR_BROKEN_PIPE`), and lock ordering:**
   - Added `had_client_writer` plus `add_writer_handle`, `remove_writer_handle`, and `is_client_writers_broken` helpers on `LinuxPipeState` so server-side named-pipe reads report `STATUS_PIPE_BROKEN` (`0xC000_014B`) / `ERROR_BROKEN_PIPE` (`109`) once the client handle and all child stdout/stderr pump writer tokens close.
   - Tracked client write handles opened via `CreateFileA`/`W`, `NtOpenFile`, and child std handle bridging (`classify_std_handle`) for both anonymous and named pipes, and preserved `server_handles` and `write_handles` membership across `DuplicateHandle`.
   - Registered server handles in `al_hook_create_named_pipe`, avoided posting stray IOCP completion packets on synchronous `ERROR_BROKEN_PIPE` returns, and mapped `STATUS_PIPE_BROKEN` (`0xC000_014B`) to `ERROR_BROKEN_PIPE` (`109`) in `hle_get_overlapped_result` (instead of `ERROR_HANDLE_EOF`).
   - Updated the overlapped named-pipe path in `hle_read_file` to acquire `pending_reads` before `read_buf` to match `drain_pending_pipe_reads` and eliminate an ABBA deadlock risk under concurrent `-j2` subprocess I/O.
3. **Named-pipe lifetime cleanup on `CloseHandle`:**
   - Ninja reuses pipe names across completed subprocess instances (`ERROR_PIPE_CONNECTED` / `0x217` fired on the second batch of jobs when `env.named_pipe_names` retained stale entries).
   - Updated `hle_close_handle` to remove entries from `env.named_pipe_names` when the last server handle for a named pipe closes, matching Win32 lifetime semantics so subsequent `CreateNamedPipeA`/`W` calls receive a fresh unconnected instance.

## Unit Test Added

- `crates/al-runtime/src/linux64_exec/tests.rs`:
  - Added `entry631_named_pipe_overlapped_connect_iocp_and_broken_pipe` verifying `ConnectNamedPipe` routing, `al_hook_create_named_pipe` server-handle tracking, overlapped `ConnectNamedPipe` -> `CreateFileA` IOCP completion, `ERROR_PIPE_CONNECTED` on already-connected pipes, `DuplicateHandle` server/writer preservation, overlapped `ReadFile` completion on client write, delayed EOF until the last writer closes, `GetOverlappedResult` mapping `0xC000_014B` to `ERROR_BROKEN_PIPE`, zero stray IOCP packets on broken-pipe synchronous failures, `DisconnectNamedPipe` reset, and fresh pipe reuse under the same name after closing the last server handle.

## Live Multi-Process Verification (`w92_631`)

Copied unmodified prebuilt Win64 binaries into `/mnt/d/AnotherLayer-cache/wsl-test-apps/w92_631/sandbox/bin/` (`ninja.exe`, `typst.exe`, `zstd.exe`, `ruff.exe`, `7z.exe`, `7z.dll`) and executed a 6-step `build.ninja` DAG under `al-run --exec`:

- `src/report.typ` (including `src/notes.typ`) -> `out/report.pdf` and `out/report.png` (`typst.exe`, parallel under `-j2`)
- `out/report.pdf` -> `out/report.pdf.zst` (`zstd.exe -q -f -9`)
- `src/data.txt` -> `out/data.txt.zst` (`zstd.exe -q -f -9`)
- `src/script.py` -> `out/ruff_report.txt` (`ruff.exe check --no-cache --exit-zero --output-file`)
- All four artifacts -> `out/bundle.7z` (`7z.exe a -t7z -m0=lzma2 -mx=3 -y`)

| Check | Result | Details |
| :--- | :--- | :--- |
| Clean build (`ninja.exe -v -j2`) | PASS (`exit_code=0`) | All 6/6 steps succeeded (`typst.exe` PDF `1753.18ms`, PNG `1399.67ms`; `zstd.exe` PDF `789.87ms`, data `888.49ms`; `ruff.exe` `2146.83ms`; `7z.exe` `1873.65ms`); `ninja.exe` `hle_calls=1153`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, `wall=10785.50ms` |
| Artifact checks | PASS | `report.pdf` (PDF 1.7, 1 page, `17,719` B), `report.png` (`794x1123` RGBA PNG, `27,684` B), `report.pdf.zst` (`13,487` B, round-trip SHA-256 `840c977a6c36b9e465f7aec0c8d0e256c0e8005cc2a1848808da32c900896c3c`), `data.txt.zst` (`77` B, round-trip SHA-256 `6d0e3feda0ef53ea9d664d7e32d9b6d6d67beb5283d908e78e43abfcf989fc22`), `ruff_report.txt` (`405` B, 2 `F401` diagnostics), `bundle.7z` (`35,162` B, `7z t`: `Everything is Ok`, 4 files / `41,653` B) |
| No-op rebuild (`ninja.exe -v`) | PASS (`exit_code=0`) | Printed `ninja: no work to do.`; `0` child spawns; `hle_calls=609`, `hle_errors=0`, `wall=142.62ms` |
| Dirty-input rebuild (`touch src/notes.typ`, `ninja.exe -v -j2`) | PARTIAL (`exit_code=1`, 3/4 steps passed) | Correctly skipped `data.txt.zst` and `ruff_report.txt` and re-ran only `report.png` (`exit_code=0`), `report.pdf` (`exit_code=0`), `report.pdf.zst` (`exit_code=0`), then `7z.exe` hit a pre-existing in-place archive update failure (`cannot move the file out/bundle.7z.tmp out/bundle.7z`, exit `0xe06d7363`, reproduced standalone on both drvfs and Linux ext4 via `ntdll.dll!NtSetInformationFile` + `RtlNtStatusToDosError`) |
| `ruff.exe format --diff` via Ninja (`build_ruff_fmt.ninja`) | PASS (`exit_code=0`) | Printed `1 file already formatted`; `ruff.exe` `463.77ms`, `ninja.exe` `937.83ms`, `hle_errors=0`, `wx_violations=0` |
| Sandbox denial: `cmd.exe /c echo hi` | PASS (`exit_code=1`, expected) | Denied with `ninja: fatal: CreateProcess: Access is denied.`; `wall=176.88ms` |
| Sandbox denial: `..\outside.exe` | PASS (`exit_code=1`, expected) | Denied with `ninja: fatal: CreateProcess: Access is denied.`; `wall=164.33ms` |

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 15s`)
  - `cargo test -p al-runtime --lib -q`: PASS (`242 passed; 0 failed; 2 ignored`, `15.08s`)
  - `cargo run -p xtask -- policy`: PASS (`1227` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
- Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (`1m 18s`)
