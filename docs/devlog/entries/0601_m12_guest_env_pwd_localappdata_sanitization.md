# Entry #601: Fix Host POSIX `PWD` Leak and Default Guest User/Temp Env Vars in `al-runtime`

**Date:** 2026-12-22
**Branch:** `entry601-m12-guest-env-pwd-localappdata-sanitization`
**Milestone:** M12 (App Compatibility)

## Summary

Entry #597 discovered that running unmodified Win64 `nu.exe` (Nushell 0.118.0) on Linux under `al-run --exec` failed with `$env.PWD is not an absolute path` unless the caller manually ran `env -u PWD`. All five guest environment variable lookup hooks in `crates/al-runtime/src/linux64_exec.rs` fell back directly to `std::env::var`, leaking the Linux host's POSIX `PWD` (such as `/mnt/c/...`) into Windows guests.

This change routes all five guest environment lookup paths through a single helper that sanitizes host `PWD` and supplies valid sandboxed Windows defaults for user and temporary directories (`APPDATA`, `LOCALAPPDATA`, `USERPROFILE`, `HOMEDRIVE`, `HOMEPATH`, `TEMP`, and `TMP`).

## What Changed and Why

### `crates/al-runtime/src/linux64_exec.rs`

- Extracted shared `DEFAULT_GUEST_*` constants for `APPDATA`, `LOCALAPPDATA`, `USERPROFILE`, `HOMEDRIVE`, `HOMEPATH`, and `TEMP`/`TMP`, reused by both `default_guest_env_var` and the initial `seeded_env` block so both paths stay in sync.
- Added `sanitize_host_env_fallback(env, name, host_val)` and `resolve_guest_env_var(env, name, wide)`:
  - Checks `env.sys_services.get_environment_variable` first so explicit guest `SetEnvironmentVariableW`/`A` overrides and seeded values always win.
  - When falling back to the host for `PWD`, maps any POSIX path starting with `/` to `current_guest_cwd(env)` instead of leaking `/mnt/...` into Win64 guests, keeps non-POSIX Windows paths as-is, and returns `None` when unset.
  - Returns the sandboxed Windows default for `APPDATA`, `LOCALAPPDATA`, `USERPROFILE`, `HOMEDRIVE`, `HOMEPATH`, `TEMP`, and `TMP` if a lookup ever falls past `sys_services`.
- Switched all five lookup hooks (`hle_get_environment_variable_a`, `hle_get_environment_variable_w`, `hle_crt_getenv`, `hle_crt_getenv_s`, and `cli8_hook_crt_wgetenv`) to call `resolve_guest_env_var`.
- Left `hle_get_environment_strings_w`/`a` untouched because they already serve the isolated `seeded_env` block with zero host env inheritance.

### `crates/al-runtime/src/linux64_exec/tests.rs`

- Added headless-CI-safe unit test `entry601_guest_env_sanitizes_host_posix_pwd_and_defaults_user_dirs` (serialized under `EXEC_SERIAL_LOCK` with `GuestTeb::install()`).
- Verifies deterministic POSIX `PWD` sanitization (both `PWD` and lowercase `pwd`), preservation of Windows `PWD` and unset `None`, fallback defaults for all user and temp variables, non-POSIX results from `hle_get_environment_variable_w`/`a`, and explicit `hle_set_environment_variable_w` overrides for both `PWD` and `LOCALAPPDATA`.

## Verification

### Automated Checks (WSL, `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`)

- `cargo fmt --all -- --check`: passed.
- `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed with 0 warnings.
- `cargo test -p al-runtime --lib -j 2 pre_emit_hle_catalog_has_no_duplicates`: `1 passed; 0 failed` (`0.43s`).
- `cargo test -p al-runtime --lib -j 2 entry601_guest_env_sanitizes_host_posix_pwd_and_defaults_user_dirs`: `1 passed; 0 failed` (`0.08s`).
- `cargo build -p al-runtime --bin al-run -j 2`: passed.
- `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed (see commit verification).

### Live Prebuilt App Checks (`w84_597`, default WSL `PWD=/mnt/c/...`, no `env -u PWD`)

- `nu.exe` 0.118.0 (`-c "[[name score]; [alpha 10] [beta 25] [gamma 15]] | where score >= 15 | sort-by score | to json -r"`): printed exact `[{"name":"gamma","score":15},{"name":"beta","score":25}]`, `exit_code=0 (ExitProcess)`, `hle_calls=82618`, `hle_errors=0`, `wall=1856.21ms`.
- `hugo.exe` v0.173.0 (`version`): printed `hugo v0.173.0-25edd77351ed79b7d1d576d192f449f2f7d6bd59 windows/amd64`, `exit_code=0 (ExitProcess)`, `hle_calls=1508`, `hle_errors=0`, `wall=1152.84ms`.
- `zig.exe` 0.17.1 (`version`): printed `0.17.1`, `exit_code=0 (crt_exit)`, `hle_calls=816`, `hle_errors=0`, `wall=5124.06ms`.
- `zig.exe` 0.17.1 (`ast-check hello.zig`): `exit_code=0 (crt_exit)`, `hle_calls=822`, `hle_errors=0`, `wall=4832.50ms`.
