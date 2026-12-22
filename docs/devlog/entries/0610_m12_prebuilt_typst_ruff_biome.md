# Entry #610: M12 Official Prebuilt Win64 Apps (`Typst`, `Ruff`, `Biome`)

**Date:** 2026-12-22
**Branch:** `entry610-m12-prebuilt-typst-ruff-biome`
**Milestone:** M12 (App Compatibility)

## Summary

Wave 87 tested three unmodified official prebuilt Windows x86_64 MSVC release binaries directly under `al-run --exec` on Linux with zero recompilation and zero source patching. All downloads and outputs stayed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w87_610/`:

| Tool | Release | License | Binary Size | SHA-256 | PE64 Stats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `typst.exe` | `v0.15.1` (`9dfd3a08`) | Apache-2.0 | 51 MiB | `081217a463adb006f8894b44227fe4b9c9e91fc85f5463d5948e8370db9bb31e` | 5 sections, 77,752 relocs, 68,482 SEH entries, 233 imports (`unresolved=0`) |
| `ruff.exe` | `0.17.8` | MIT | 27 MiB | `0391f88796936e274b9bd441e96ee71339d7cf55f7528c310d432ea3a6d1d59e` | 6 sections, 30,674 relocs, 68,358 SEH entries, 168 imports (`unresolved=0`) |
| `biome.exe` | `@biomejs/biome@2.6.11` | MIT / Apache-2.0 | 103 MiB | `e9d5bfdb7fbcad553b1b3633b2001c6bba7d0c231c59618aaca8e749d3b7eb07` | 5 sections, 171,104 relocs, 264,785 SEH entries, 235 imports (`unresolved=0`) |

All three ran `--version` and real workloads with `wx_violations=0`, `hle_errors=0`, `rows_lost=0`, and `live_com_leaked=0`. Deeper in-place rewrite testing also caught one real Win32 `LastError` contract bug in `crates/al-runtime/src/linux64_exec.rs` (outside this worker's allowed file scope, so left unmodified and documented below for follow-up).

## Workload Results

### 1. `typst.exe` (`v0.15.1`)

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | Printed `typst 0.15.1 (9dfd3a08)`; `2,111` HLE calls, `1010.96ms` |
| `compile doc.typ doc.pdf` | PASS (`exit_code=0`) | Generated valid 44 KiB `%PDF-1.7` ending with `%%EOF`; `77,054` HLE calls, `738.34ms` |
| `compile doc.typ doc.png --ppi 144` | PASS (`exit_code=0`) | Generated 224 KiB PNG; `67,815` HLE calls, `733.06ms` |
| `compile sub/doc.typ sub/doc.svg` | PASS (`exit_code=0`) | Generated valid 258 KiB `<svg>` document; `55,021` HLE calls, `1175.44ms` |
| `compile multi.typ multi-{p}.png --ppi 96` | PASS (`exit_code=0`) | Rendered `multi-1.png` (11 KiB) and `multi-2.png` (12 KiB); `12,556` HLE calls, `1692.48ms` |
| `query sub/doc.typ heading --format json` | PASS (`exit_code=0`) | Emitted all 4 section headings as JSON; `51,518` HLE calls, `2128.64ms` |
| `compile - - --format pdf` (stdin/stdout) | PASS (`exit_code=0`) | Generated valid 45 KiB `%PDF-1.7` on stdout from piped stdin |
| `compile main.typ main.pdf` (`#include` + `#image`) | PASS (`exit_code=0`) | Generated 196 KiB PDF embedding `doc.png` from an included `.typ` file; `16,440` HLE calls, `795.41ms` |
| `eval query(heading) --in main.typ` | PASS (`exit_code=0`) | Emitted included heading JSON; `9,035` HLE calls, `812.90ms` |

Visual inspection of `out/doc.png` confirmed crisp rendering of the blue banner, numbered headings, amber callout box, zebra-striped table, damped harmonic oscillator and Gaussian integral equations, circle, rounded rectangle, and triangle polygon. Both `stress/multi-1.png` (Page One) and `stress/multi-2.png` (Page Two with `x^2 + y^2 = z^2`) also rendered cleanly.

### 2. `ruff.exe` (`0.17.8`)

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | Printed `ruff 0.17.8`; `153` HLE calls, `545.61ms` |
| `check --no-cache sample.py` | PASS (`exit_code=1`, expected) | Reported 5 real diagnostics (`I001`, 3x `F401`, `F841`); `2,062` HLE calls, `502.64ms` |
| `format --no-cache --check sample.py` | PASS (`exit_code=1`, expected) | Printed exact formatting diff; `2,200` HLE calls |
| `check pkg` (cold, `pyproject.toml` + cache) | PASS (`exit_code=1`, expected) | 36 diagnostics across 6 files, created `.ruff_cache/0.17.8`, `CACHEDIR.TAG`, `.gitignore`; `42,983` HLE calls, `3593.81ms` |
| `check pkg` (warm cache hit) | PASS (`exit_code=1`, expected) | Reused `.ruff_cache` and dropped HLE calls from `42,983` to `8,139` |
| `rule F401` | PASS (`exit_code=0`) | Printed full rule documentation |
| `format --no-cache grow.py` (12 B to 20 B) | PASS (`exit_code=0`) | Cleanly expanded `x=1+2` / `y=3*4` to `x = 1 + 2` / `y = 3 * 4`; `2,060` HLE calls, `632.51ms` |
| `format --no-cache sample_fmt.py` (shrink in place) | BUG (`exit_code=0`, stale tail) | File stayed 375 B with trailing `lues ) )` from prior content; re-run fails to parse line 20 |
| `check --fix pkg` (6 files, shrink in place) | BUG (`exit_code=1`, stale tail) | All 6 `mod_*.py` stayed 375 B with trailing `ore:', compute_score( values ) )` |
| `check --no-cache Z:\mnt\d\...\sample.py` | Expected `E902` | VFS sandbox does not map `Z:\` to host `/` |

### 3. `biome.exe` (`@biomejs/biome@2.6.11`)

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | Printed `Version: 2.6.11`; `126` HLE calls, `1750.56ms` |
| `lint sample.ts` | PASS (`exit_code=1`, expected) | Reported 1 error + 3 warnings (`noUnusedImports`, `useConst`, `noUnusedVariables`, `noDoubleEquals`); `4,570` HLE calls, `1779.28ms` |
| `format sample.ts sample.json` | PASS (`exit_code=1`, expected) | Printed diffs for both TS and JSON; `4,438` HLE calls, `1787.83ms` |
| `format --write sample_fmt.ts sample_fmt.json` | PASS (`exit_code=0`) | Cleanly shrank `sample_fmt.ts` (347 B to 340 B, no stale tail) and formatted `sample_fmt.json` (97 B to 104 B); `3,282` HLE calls, `1660.36ms` |
| `check src` (`biome.json`, 12 files) | PASS (`exit_code=1`, expected) | Found 18 errors and 18 warnings; `14,495` HLE calls, `18932.27ms` |
| `check --write src` (12 files) | PASS (`exit_code=1`, expected) | Fixed 12 files cleanly (`let` to `const`, spacing, quotes); `12,314` HLE calls, `5657.74ms` |
| `ci src` (12 files) | PASS (`exit_code=1`, expected) | Validated 12 files; `20,209` HLE calls, `26396.08ms` |
| `check --write --unsafe shrink.ts` | PASS (`exit_code=0`) | Cleanly shrank `shrink.ts` from 347 B to 303 B (removed unused import, renamed `_unusedFlag`, changed `==` to `===`); `2,847` HLE calls, `1948.36ms` |

## Real Bug Found (Needs `crates/al-runtime/` Follow-Up)

When `ruff.exe` rewrites an existing file to a shorter length (`ruff format` or `ruff check --fix`), stale trailing bytes remain at the end of the file. Disassembling `ruff.exe` at `0x140253680..0x1402536f9` confirmed the exact Win32 sequence:

1. Calls `CreateFileW` (`0x14127f0c8`) with `OPEN_ALWAYS` (`4`) or `CREATE_ALWAYS` (`2`) on an existing file.
2. Calls `SetFileTime(handle, NULL, NULL, &0xFFFF_FFFF_FFFF_FFFF)` (`0x14127f1b0` at `0x140253693`, the Win32 sentinel to disable automatic last-write-time updates).
3. Calls `GetLastError()` (`0x14127f278` at `0x1402536a1`) and compares against `0xB7` (`ERROR_ALREADY_EXISTS = 183`).
4. Skips `SetFileInformationByHandle(handle, FileAllocationInfo(5), &0, 8)` (and its `FileEndOfFileInfo(6)` fallback) if `GetLastError()` is not `183`.

Two lines in `crates/al-runtime/src/linux64_exec.rs` (not touched here to stay within strict file disjointness) cause `GetLastError()` to return `0` instead of `183`:

- `open_linux_host_file_handle` (`linux64_exec.rs:7509`) always calls `set_last_error(0)` instead of `ERROR_ALREADY_EXISTS (183)` when `CREATE_ALWAYS` (`2`) or `OPEN_ALWAYS` (`4`) opens a path that already existed before `opts.open(&host_path)`.
- `hle_set_file_time` (`linux64_exec.rs:9471`) always calls `set_last_error(0)` on success, which overwrites `ERROR_ALREADY_EXISTS` between `CreateFileW` and `GetLastError()`. It should also ignore the `u64::MAX` (`0xFFFF_FFFF_FFFF_FFFF`) / `u64::MAX - 1` Win32 no-update sentinels instead of passing empty `FileTimes` to `set_times`.

## Code Changes

No Rust files required edits inside `crates/al-hle/src/win64_os_ext/` or `crates/al-hle/src/vfs.rs` for this pass. Both `open_linux_host_file_handle` and `hle_set_file_time` live in `crates/al-runtime/src/linux64_exec.rs`, outside this branch's allowed edit scope.

## Verification

- `cargo fmt --all -- --check`: passed (no Rust changes)
- `cargo run -p xtask -- policy`: passed
- `cargo run -p xtask -- devlog-check`: passed
- `doc.png`, `multi-1.png`, and `multi-2.png` visually inspected via `read_file`
