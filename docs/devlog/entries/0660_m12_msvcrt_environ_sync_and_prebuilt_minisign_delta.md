# Entry #660: M12 `msvcrt!_environ` Live Sync and Prebuilt `minisign.exe` / `delta.exe`

**Date:** 2026-12-23
**Branch:** `entry660-m12-msvcrt-environ-sync-and-prebuilt-minisign-delta`
**Milestone:** M12 (App Compatibility)

## Summary

This entry finishes the Entry #656 follow-up for live `msvcrt!_environ` / `_wenviron` syncing inside `crates/al-hle/src/win64_os_ext/`, tests two more official unmodified Windows x64 binaries (`minisign.exe` 2.0.1 and `delta.exe` 0.25.0), and wires the `al-hle` side of `\Device\CNG` / `\Device\KsecDD` CSPRNG IOCTLs.

Key results:
- **TinyCC 0.9.27 (`AL_TCC_TEST=jit_ok_660 tcc.exe -run args_env.c hello world 42`):** now passes end-to-end with `exit_code=0`, `ARGC=4`, `GETENV=jit_ok_660`, `ENVIRON=AL_TCC_TEST=jit_ok_660`, `FOUND_ENV=1`, `hle_errors=0`, and `wx_violations=0`.
- **delta.exe 0.25.0 (`dandavison/delta`, official `x86_64-pc-windows-msvc` release, MIT, Rust):** passes with `100.0%` import coverage (`402` imports, `unsupported=0`), `--version` exit `0`, `--paging=never --color-only` exit `0` (`1559` bytes with ANSI escapes), and `--paging=never --side-by-side` exit `0` (`2581` bytes with ANSI escapes and Unicode box layout).
- **minisign.exe 2.0.1 (`jedisct1/minisign`, official `win64` `x86_64` release, ISC, Zig + C):** `100.0%` import coverage (`132` imports, `unsupported=0`), `-v` exits `0` printing `minisign 2.0.1` (`hle_errors=0`, `wx_violations=0`). Key generation (`-G -W`) hits `panic: CSPRNG unavailable` because `al-runtime`'s `hle_nt_open_file` (`crates/al-runtime/src/linux64_exec.rs`) overrides `alacritty_ext::hle_nt_open_file` and does not yet special-case `\Device\CNG` (outside this entry's file scope).

Zero external crates were added. Only `crates/al-hle/src/win64_os_ext/ucrt_cli_ext.rs`, `crates/al-hle/src/win64_os_ext/uv_ext.rs`, `crates/al-hle/src/win64_os_ext/alacritty_ext.rs`, and this devlog entry were touched.

## Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`ucrt_cli_ext.rs` (live `_environ` / `_wenviron` sync):**
   - Root cause: `al-runtime` populates `crt_data.environ` with only the 17 seeded Windows sandbox variables, while `getenv()` falls back to the live host process environment. Reading `extern char **_environ` directly via `msvcrt.dll!_environ` (which delegates to `ucrt_cli_ext::hle_crt_p_environ()`) therefore missed `AL_TCC_TEST`.
   - Fix: added `merge_environ_entries(base_entries, host_vars)` and `UcrtCliState::sync_environ()`, backed by `AtomicPtr` slots and a `SyncedEnvironCache` that retains prior buffers so guest pointers remain valid across refreshes. Base sandbox variables keep precedence, keys are deduplicated ASCII case-insensitively, and entries with empty keys, embedded `=`, or NUL bytes are skipped.
   - Unit test: `merge_environ_entries_dedups_and_preserves_base_precedence`.

2. **`uv_ext.rs` and `alacritty_ext.rs` (`\Device\CNG` / `\Device\KsecDD` CSPRNG IOCTLs):**
   - Added `FallbackHandle::Cng`, `UvExtState::open_cng_handle()`, and `IOCTL_KSEC_RNG` (`0x0039_0004`) / `IOCTL_KSEC_RANDOM_FILL_BUFFER` (`0x0039_0008`) handling in `hle_nt_device_io_control_file`, filling output buffers via `super::bcrypt::fill_os_csprng`.
   - Rejects unknown handles and non-CNG AFD socket handles with `NTSTATUS_INVALID_HANDLE`; accepts `is_cng_handle(h)` or a runtime-tracked file handle from `active_hooks().is_known_file_handle`.
   - Routed `\device\cng` and `\device\ksecdd` in `alacritty_ext::hle_nt_open_file` to `uv_ext.open_cng_handle()`.
   - Unit test: `cng_device_ioctl_fills_csprng_and_rejects_non_cng_handle`.

## Follow-Up Noted

- In `crates/al-runtime/src/linux64_exec.rs` (`hle_nt_open_file`, around lines 25583-25636), add a `\Device\CNG` / `\Device\KsecDD` branch alongside `\Device\Null` and `\Device\NamedPipe\` so `minisign.exe -G -W`, `-S`, and `-V` can open the CNG device and reach `uv_ext::hle_nt_device_io_control_file`.

## Live Verification (WSL)

All guest runs used `timeout 15s` with `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`. Prebuilt test apps live under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w99_660/` (and TinyCC under `w98_656/`).

| Test | Exit | `hle_calls` / `hle_errors` | `wx_violations` | Wall | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AL_TCC_TEST=jit_ok_660 tcc.exe -run args_env.c hello world 42` | `0` (`crt_exit`) | `552` / `0` | `0` | `2634.05ms` | Printed `ARGC=4`, `GETENV=jit_ok_660`, `ENVIRON=AL_TCC_TEST=jit_ok_660`, `FOUND_ENV=1` |
| `delta.exe --version` (0.25.0, MSVC) | `0` (`ExitProcess`) | `6113` / `0` | `0` | `2280.84ms` | Printed `delta 0.25.0` |
| `delta.exe --paging=never --color-only` | `0` | - | `0` | - | `1559` bytes, ANSI escapes present |
| `delta.exe --paging=never --side-by-side` | `0` | - | `0` | - | `2581` bytes, ANSI escapes and side-by-side layout present |
| `minisign.exe -v` (2.0.1, x86_64) | `0` (`crt_exit`) | `10` / `0` | `0` | `1486.93ms` | Printed `minisign 2.0.1` |
| `minisign.exe -G -W -p test.pub -s test.key -f` | `3` (`ExitProcess`) | `32` / `0` | `0` | `118.94ms` | Diagnosed: `CSPRNG unavailable` (`al-runtime` `hle_nt_open_file` needs `\Device\CNG` branch) |

## Checks

- Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS
  - `cargo test -p al-hle --lib -q`: `1096 passed; 0 failed; 1 ignored` (`11.91s`)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed` (`0.03s`)
  - `cargo run -p xtask -- policy`: PASS
  - `cargo run -p xtask -- devlog-check`: PASS
