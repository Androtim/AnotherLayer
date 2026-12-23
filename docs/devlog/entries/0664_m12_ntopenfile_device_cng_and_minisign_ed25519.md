# Entry 0664: M12 `\Device\CNG` in `NtOpenFile` and Unmodified `minisign.exe` 2.0.1

## Summary

Entry 0660 wired `\Device\CNG` and `\Device\KsecDD` CSPRNG IOCTLs (`IOCTL_KSEC_RNG`, `IOCTL_KSEC_RANDOM_FILL_BUFFER`) in `crates/al-hle/src/win64_os_ext/uv_ext.rs` and `alacritty_ext.rs`. However, `al-runtime`'s `hle_nt_open_file` overrides `alacritty_ext::hle_nt_open_file` and did not yet recognize `\Device\CNG` or `\Device\KsecDD`, causing unmodified `minisign.exe 2.0.1` (`-G -W`) to fail with `CSPRNG unavailable`.

This change adds case-insensitive `\Device\CNG` and `\Device\KsecDD` handling (with `/` normalized to `\`) in `crates/al-runtime/src/linux64_exec.rs` for both `NtOpenFile` and the `NtCreateFile` hook (`uv_hook_open_file_handle`), using a shared `/dev/null`-backed handle helper registered in `env.files`.

## Changes

- `crates/al-runtime/src/linux64_exec.rs`:
  - Added `is_nt_cng_device_path` (matches `\device\cng` and `\device\ksecdd` case-insensitively after normalizing `/` to `\`).
  - Added `open_runtime_null_backed_handle` and reused it across `\Device\Null`, `\Device\CNG` / `\Device\KsecDD` in `hle_nt_open_file`, `uv_hook_open_file_handle`, and `uv_hook_open_afd_handle`.
  - Because the handle lives in `env.files` under `env.next_handle`, `uv_ext::hle_nt_device_io_control_file` recognizes it via `is_known_file_handle` and fills CSPRNG bytes, and `hle_close_handle` (and `NtClose` via `cli7_hook_close_handle`) removes it cleanly with no handle-space collisions or leaks.
- `crates/al-runtime/src/linux64_exec/tests.rs`:
  - Added `entry664_nt_open_file_device_cng_and_ksecdd_csprng_lifecycle` covering `\Device\CNG`, `\device\ksecdd`, `/Device/cng`, both `IOCTL_KSEC_RANDOM_FILL_BUFFER` and `IOCTL_KSEC_RNG`, `hle_close_handle` cleanup (confirming `STATUS_INVALID_HANDLE` after close), and `uv_hook_open_file_handle`.

## Verification

- Live unmodified `minisign.exe 2.0.1` under WSL `al-run --no-gpu` (keys and payloads in `/mnt/d/AnotherLayer-cache/wsl-test-apps/w100_664/`, `timeout 15s` per run):
  - Default SLH-DSA:
    - `-G -W -p test.pub -s test.key -f`: `exit_code=0`, `hle_errors=0`, `test.key` (263 B), `test.pub` (114 B)
    - `-S -s test.key -m payload.txt -t "signed under AnotherLayer"`: `exit_code=0`, created `payload.txt.minisig2` (10587 B)
    - `-V -p test.pub -m payload.txt`: `exit_code=0`, printed `Signature and comment signature verified` and `Trusted comment: signed under AnotherLayer`
    - `-V -p test.pub -m payload_tampered.txt -x payload.txt.minisig2` (1-byte flip): `exit_code=1`, printed `Signature verification failed`
  - Ed25519 (`-E`):
    - `-G -E -W -p ed.pub -s ed.key -f`: `exit_code=0`, `hle_errors=0`
    - `-S -s ed.key -m payload_ed.txt -t "signed under AnotherLayer"`: `exit_code=0`, created `payload_ed.txt.minisig` (287 B)
    - `-V -p ed.pub -m payload_ed.txt`: `exit_code=0`, printed `Signature and comment signature verified` and `Trusted comment: signed under AnotherLayer`
    - `-V -p ed.pub -m payload_ed_tampered.txt -x payload_ed.txt.minisig` (1-byte flip): `exit_code=1`, printed `Signature verification failed`
- Checks:
  - Windows: `cargo clippy -p al-runtime --tests -j 2 -- -D warnings` (passed)
  - WSL: `cargo fmt --all -- --check`, `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`, `cargo test -p al-runtime --lib -q`, `xtask policy`, `xtask devlog-check`
