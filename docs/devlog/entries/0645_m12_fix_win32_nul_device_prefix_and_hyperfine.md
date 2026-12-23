# Entry #645: M12 Win32 `\\.\NUL` Device Prefix & Default `hyperfine.exe`

**Date:** 2026-12-23
**Branch:** `entry645-m12-fix-win32-nul-device-prefix-and-hyperfine`
**Milestone:** M12 (App Compatibility)

## Summary

In Entry #642, unmodified `hyperfine.exe` v2.0.0 ran only when given `--input empty.in --show-output`, because default mode opens `\\.\NUL` for redirected child stdin/stdout/stderr and `normalize_guest_path` rejected the `\\.\` prefix before checking for `NUL`.

This entry fixes Win32 device prefix handling in `crates/al-runtime/src/linux64_exec.rs` using two small shared helpers (`strip_win32_device_prefix` and `is_nul_device_name`), adds focused unit tests in `crates/al-runtime/src/linux64_exec/tests.rs`, and verifies unmodified `hyperfine.exe` v2.0.0 in default mode on Linux WSL alongside `rclone.exe` and `node.exe` regression checks.

Zero external crates were added. Only `crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/tests.rs`, and this devlog entry were modified.

## Runtime Fix (`crates/al-runtime/src/linux64_exec.rs`)

1. **Shared device prefix helpers (`strip_win32_device_prefix`, `is_nul_device_name`):**
   - `strip_win32_device_prefix` strips `\\.\`, `\\?\`, `\??\`, `//./`, and `//?/`.
   - `is_nul_device_name` matches `NUL` and `nul:` case-insensitively.
2. **`normalize_guest_path`:**
   - Checks `is_nul_device_name(strip_win32_device_prefix(trimmed))` before prefix and UNC rejection, so `NUL`, `nul:`, `\\.\NUL`, `\\.\nul:`, `\\?\NUL`, `\??\NUL`, `//./NUL`, and `//?/NUL` all resolve to `NormalizedGuestPath::DeviceNull` (`/dev/null`).
   - Leaves `\\.\` unstripped for non-`NUL` paths so existing UNC and traversal guards still reject `\\.\\etc\passwd`, `\\.\UNC\server\share`, and `\\.\server\share`.
   - Because `CreateFileW`, `CreateFileA`, `CreateFile2`, and `NtCreateFile` (`uv_hook_open_file_handle`) all go through `create_file_common_with_flags` -> `resolve_linux_path` -> `normalize_guest_path`, every Win32 and NT open path now handles these device prefixes consistently.
3. **CRT open hooks (`open_crt_fd_by_path`, `gfinal_hook_open_fd_flags`):**
   - Replaced duplicated `.trim_start_matches(r"\\.\").trim_start_matches(r"\\?\")` and `norm.eq_ignore_ascii_case("NUL")` checks with `strip_win32_device_prefix` and `is_nul_device_name`, so `\??\`, `//./`, `//?/`, and `nul:` also work consistently for `CON`, `CONIN$`, `CONOUT$`, `CONERR$`, and `NUL`.
4. **Unit tests (`crates/al-runtime/src/linux64_exec/tests.rs`):**
   - Added coverage in `guest_path_normalization_sandbox_c_root_and_traversal_guards` for 12 `NUL` / prefix variants, `strip_win32_device_prefix` on `CONOUT$`, `CONIN$`, and `CON`, and rejection checks for `\\.\\etc\passwd`, `\\.\UNC\server\share`, and `\\.\server\share`.

## Live Run Results (`al-run --exec --no-gpu`)

All outputs and logs were written under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w95_645/work/` using cached official binaries from `w94_642/`, `w88_613/`, and `w93_636/`.

| Test | Command | Exit | HLE Calls / Errors | W^X Violations | Wall Time | Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `hyperfine.exe` default mode | `--shell=none --runs 5 --export-json bench_default.json "D:/curl.exe --version"` | `0` (`crt_exit`) | `6091` / `0` | `0` | `5165.51 ms` | Schema v2 JSON, `count=5`, `exits=[0, 0, 0, 0, 0]`, `mean=738.96 ms` (`min=544.05`, `max=1011.25`) |
| `hyperfine.exe` side-by-side | `--shell=none --runs 3 --export-json bench_pair.json --export-markdown bench_pair.md "D:/curl.exe --version" "D:/zstd.exe --version"` | `0` (`crt_exit`) | `9015` / `0` | `0` | `6514.24 ms` | Schema v2 JSON + Markdown table: `curl.exe` `916.26 ms` vs `zstd.exe` `429.74 ms` (`-53.1%`, `2.1x faster`), all exits `0` |
| `rclone.exe` regression | `version` (`timeout 15s`) | `0` (`ExitProcess`) | `5807` / `0` | `0` | `5750.67 ms` | Printed `rclone v1.76.1` (`go1.27.5`, `windows/amd64`) |
| `node.exe` regression | `-e "console.log(2+2)"` (`timeout 15s`) | `0` (`ExitProcess`) | `42822` / `0` | `0` | `1105.44 ms` | Printed `4` |

### Generated Markdown (`bench_pair.md`)

```markdown
| Command | Mean Wall Time [ms] | Change | Factor |
|:---|---:|---:|:---|
| `D:/curl.exe --version` | 916.3 ± 176.4 |  |  |
| `D:/zstd.exe --version` | 429.7 ± 117.3 | -53.1% | (2.1x faster) |
```

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-runtime --lib -q`: passed (`244 passed; 0 failed; 2 ignored; 14.01s`)
  - `cargo run -p xtask -- policy`: passed (`1247` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
