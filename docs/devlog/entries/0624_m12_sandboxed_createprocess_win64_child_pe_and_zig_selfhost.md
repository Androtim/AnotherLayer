# Entry #624: M12 Sandboxed Win64 Child-PE `CreateProcessA`/`CreateProcessW` and `zig.exe` Self-Host LLD Link

**Date:** 2026-12-22
**Branch:** `entry624-m12-sandboxed-createprocess-win64-child-pe-and-zig-selfhost`
**Milestone:** M12 (App Compatibility)

## Summary

Implemented general, strictly sandboxed Win64 child-PE spawning for `KERNEL32.dll!CreateProcessA` and `KERNEL32.dll!CreateProcessW` (plus `kernelbase.dll`) in `crates/al-runtime/src/linux64_exec.rs`, along with the NT anonymous pipe primitives used by Zig 0.17.1's standard library (`NtOpenFile` on `\Device\Null` / `\Device\NamedPipe\` / pipe server handles, `NtCreateNamedPipeFile` with empty `ObjectName`, and `STATUS_PIPE_BROKEN` translation in `NtReadFile`). This unblocks unmodified Win64 `zig.exe 0.17.1` self-spawning its own LLD linker to emit a working Win64 `hello_win.exe` (exit code `0`) that runs directly back under `al-run --exec` (exit code `0`), while keeping non-sandboxed commands such as `ninja.exe -v`'s `"echo STAMP out/gen.stamp"` denied with `ERROR_ACCESS_DENIED` (`5`).

## Changes

- `crates/al-runtime/src/linux64_exec.rs`:
  - Routed `kernel32.dll` / `kernelbase.dll` `CreateProcessA` and `CreateProcessW` in `resolve_linux_hle_target` to runtime handlers (`hle_create_process_a`, `hle_create_process_w`).
  - Preserved existing ConPTY delegation when `EXTENDED_STARTUPINFO_PRESENT` and `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE` are present in `STARTUPINFOEXW`.
  - Added strict sandbox executable resolution (`resolve_sandboxed_pe64_target` / `resolve_strict_sandbox_win32_path`): resolves `lpApplicationName` or the first token of `lpCommandLine` strictly inside mounted VFS roots (checking guest cwd, parent executable directory, and `T:\`), rejects UNC/POSIX paths, `..` traversal, control characters, and symlink escapes, supports case-insensitive matching inside the sandbox root with post-canonicalization containment re-checks, and verifies a valid Win64 PE32+ signature (`MZ`, `PE\0\0`, machine `0x8664`, optional header magic `0x020b`). All disallowed targets return `0`, zero `PROCESS_INFORMATION`, and set `ERROR_ACCESS_DENIED` (`5`).
  - Added child process nesting depth guard (`AL_CHILD_DEPTH` <= `16`) and safe `--guest-args` formatting (`format_al_run_guest_args`) when spawning `std::env::current_exe()` (`al-run --exec <child_pe>`).
  - Bridged `STARTUPINFO.dwFlags & STARTF_USESTDHANDLES` (`hStdInput`, `hStdOutput`, `hStdError`) for std sentinels, host files (`try_clone()`), and named/anonymous pipes (`ChildIoPump` threads with writer-token lifetime protection so parent readers do not observe premature EOF before child output finishes flushing).
  - Updated `ConPtyChildState` (`poll_exit_code`, `kill_and_reap`) to join IO pump threads on exit/termination, updated `hle_wait_for_multiple_objects` to support child process and terminated thread handles, and updated `hle_close_handle` to remove exited child entries from `conpty_children` while keeping live children tracked for teardown reaping.
  - Added `ntdll.dll!NtOpenFile` and `ntdll.dll!NtCreateNamedPipeFile` overrides in `resolve_linux_hle_target` supporting `\Device\Null`, `\Device\NamedPipe\`, empty-name anonymous pipe server creation (`RootDirectory = \Device\NamedPipe\`), and empty-name client opening (`RootDirectory = server_handle`).
  - Mapped `ERROR_BROKEN_PIPE` (`109`) to `STATUS_PIPE_BROKEN` (`0xC000_014B`) and `ERROR_ACCESS_DENIED` (`5`) to `STATUS_ACCESS_DENIED` (`0xC000_0022`) in `hle_nt_read_file`.
- `crates/al-runtime/src/linux64_exec/tests.rs`:
  - Added `entry624_sandboxed_createprocess_validation_and_handle_lifecycle` covering `resolve_linux_hle_target` routing, nesting depth limits, PE32+ vs PE32/ELF/text validation, command-line tokenization and quoting, sandbox escape rejections (`ERROR_ACCESS_DENIED` + zeroed `PROCESS_INFORMATION`), real child handle lifecycle (`WaitForSingleObject`, `WaitForMultipleObjects`, `GetExitCodeProcess`, `CloseHandle`), and the NT anonymous pipe sequence including `STATUS_PIPE_BROKEN` on EOF.

## Live Verification (`w91_624`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`) and ran unmodified binaries under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w91_624/`:

| Tool & Command | Result | Details |
| :--- | :--- | :--- |
| `ninja.exe -v` | PASS (`exit_code=1`, expected) | Denied `"echo STAMP out/gen.stamp"` with `ninja: fatal: CreateProcess: Access is denied.`; `hle_calls=492`, `hle_errors=0`, `wx_violations=0`, `wall=335.50ms` |
| `zig.exe build-exe hello.zig -target x86_64-windows-gnu -femit-bin=hello_win.exe --cache-dir zig-cache --global-cache-dir zig-global-cache` | PASS (`exit_code=0`) | Self-spawned `zig.exe` via `CreateProcessW` (`pid=27278`, `depth=1`) to run LLD; emitted `1,873,408` B Win64 PE32+ `hello_win.exe`; `hle_calls=21,738,152`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, `wall=73013.33ms` |
| `hello_win.exe` under `al-run --exec` | PASS (`exit_code=0`) | Printed `hello from zig win64`; `hle_calls=11`, `hle_errors=0`, `wx_violations=0`, `wall=170.73ms` |

Key trace counts from `zig_win64.trace.json`: `KERNEL32.dll!CreateProcessW=1`, `ntdll.dll!NtCreateNamedPipeFile=1`, `ntdll.dll!NtOpenFile=4`, `ntdll.dll!NtWaitForSingleObject=1`, `KERNEL32.dll!ReadFile=3721`.

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: PASS (`16.32s`)
  - `cargo test -p al-runtime --lib -q`: PASS (`241 passed; 0 failed; 2 ignored`, `23.88s`)
  - `cargo run -p xtask -- policy`: PASS (`1214` files scanned)
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated)
