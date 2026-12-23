# Entry #644: M12 PE64 TLS Directory `Size < 40` Fix and TinyCC 0.9.27 Live Check

**Date:** 2026-12-23
**Branch:** `entry644-m12-al-loader-pe64-tls-size24-and-tcc`
**Milestone:** M12 (App Compatibility)

## Summary

This entry fixes the PE64 static TLS directory parser bug discovered in Entry #642, where `al-loader` rejected Fabrice Bellard's unmodified Tiny C Compiler (`tcc.exe` and `libtcc.dll` 0.9.27) because both binaries record `DataDirectory[9].Size = 24` even though a full 40-byte `IMAGE_TLS_DIRECTORY64` sits on disk in `.tls`.

With this fix:
- `parse_tls_directory`, `parse_static_tls`, and `parse_static_tls_from_mapped` in `crates/al-loader/src/tls.rs` now match the real Windows PE loader: whenever `DataDirectory[9].VirtualAddress != 0`, they ignore `DataDirectory[9].Size` and parse the full 40-byte `IMAGE_TLS_DIRECTORY64` as long as all 40 bytes stay inside valid section, file, and mapped-image bounds.
- Both unmodified `tcc.exe` and `libtcc.dll` 0.9.27 now pass `al-run --inspect` cleanly with `Static TLS: 3 B template + 0 B zero-fill (2 callbacks)`.
- Live `al-run --exec <path> --no-gpu` testing cleared PE64 parsing completely and narrowed the remaining TinyCC blocker to a single missing HLE export: `msvcrt.dll!_snprintf` (outside this branch's file scope, noted below).

Zero external crates were added. Only `crates/al-loader/src/tls.rs`, `crates/al-loader/tests/pe64_spec_abi_and_fuzz.rs`, and this devlog entry were touched.

## Loader Fix (`crates/al-loader/src/tls.rs`)

- In `parse_tls_directory`, `parse_static_tls`, and `parse_static_tls_from_mapped`:
  - Changed `.filter(|d| d.is_present())` to `.filter(|d| d.virtual_address != 0)` so `Size == 0` with a non-zero `VirtualAddress` is handled consistently with Windows.
  - Removed the `if (dir.size as usize) < TLS_DIRECTORY64_SIZE` error check that rejected valid binaries with `Size = 24` (`sizeof(IMAGE_TLS_DIRECTORY32)`).
  - Kept all existing section raw-bound checks, file buffer end checks, mapped `SizeOfImage` bounds checks, template range checks, `AddressOfIndex` bounds checks, and callback table termination/cap checks intact for the full 40-byte read.
- Added unit tests in `crates/al-loader/src/tls.rs`:
  - `parses_tls_directory_with_short_or_zero_size_when_in_bounds`: verifies `Size == 24`, `Size == 0`, and `Size == 40` all decode the full 40-byte `IMAGE_TLS_DIRECTORY64` (template bytes, `size_of_zero_fill`, `alignment_bytes`, and callbacks) across all three parser entry points.
  - `rejects_short_size_tls_directory_when_truncated_out_of_bounds`: verifies `Size == 24` is still rejected when only 24 bytes remain in section raw data, the file buffer, or the mapped image.
  - `returns_none_when_tls_virtual_address_is_zero`: verifies `VirtualAddress == 0` returns `Ok(None)` for `Size` values `0`, `24`, and `40`.
- Updated the regression test in `crates/al-loader/tests/pe64_spec_abi_and_fuzz.rs` (`entry320_pdata_tls_reloc_and_section_bounds_regressions`) that previously asserted `parse_static_tls_from_mapped` rejects `dir.size = 20`. It now asserts `dir.size = 20` succeeds when 40 bytes fit inside `SizeOfImage` and fails when only 20 bytes remain.

## Live TinyCC 0.9.27 Test Results (WSL)

Binaries were read from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w94_642/prebuilt/tcc-0.9.27-win64-bin/tcc/`, with new test source and logs stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w95_644/`. All guest runs used `timeout 15s`.

On-disk `DataDirectory[9]` measurements:
- `tcc.exe` (23,552 bytes): RVA `0xa000`, Size `24`, section `.tls`, file offset `0x5a00`, `sec_raw_remaining=512`, `file_remaining=512`, `start=0x40a031`, `end=0x40a034`, `idx=0x407050`, `cb=0x409040`, `zero_fill=0`, `chars=0x0`.
- `libtcc.dll` (156,160 bytes): RVA `0x50000`, Size `24`, section `.tls`, file offset `0x25e00`, `sec_raw_remaining=512`, `file_remaining=1024`, `start=0x621d0031`, `end=0x621d0034`, `idx=0x621cb860`, `cb=0x621cf030`, `zero_fill=0`, `chars=0x0`.

| Command | Exit | Result |
| :--- | ---: | :--- |
| `al-run --inspect tcc.exe` | `0` | Passed. `Static TLS: 3 B template + 0 B zero-fill (2 callbacks)` |
| `al-run --inspect libtcc.dll` | `0` | Passed. `Static TLS: 3 B template + 0 B zero-fill (2 callbacks)` |
| `al-run --exec tcc.exe --guest-args "-v" --no-gpu` | `1` | Blocked at import resolution: missing `msvcrt.dll!_snprintf` (which also blocked loading `libtcc.dll` and its 21 imported symbols) |
| `al-run --exec tcc.exe --guest-args ".../fib.c -o .../fib.exe" --no-gpu` | `1` | Same import blocker (`msvcrt.dll!_snprintf`); `fib.exe` was not produced |
| `al-run --exec tcc.exe --guest-args "-run .../fib.c" --no-gpu` | `1` | Same import blocker (`msvcrt.dll!_snprintf`) |

Note: `fib.exe` could not be executed because `tcc.exe` stopped at import resolution before running. Adding `msvcrt.dll!_snprintf` in `crates/al-hle/` is the next step (not edited here to stay strictly within this task's file scope).

## Verification

- **Windows** (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-loader --tests -- -D warnings`: passed.
  - `cargo test -p al-loader`: passed (`72` unit tests and all integration test binaries green).
- **WSL** (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-loader -q`: passed.
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: passed.
