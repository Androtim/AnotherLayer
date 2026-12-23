# Entry #669: M12 MinGW `msvcrt.dll` `_stat`/`_wfindfirst`/`_wfindnext` Exports and Prebuilt `optipng.exe` & `tokei.exe`

**Date:** 2026-12-23
**Branch:** `entry669-m12-msvcrt-mingw-stat-wfind-and-prebuilt-optipng-tokei`
**Milestone:** M12 (App Compatibility)

## Summary

Added the 3 missing MinGW `msvcrt.dll` exports uncovered by Entry #665 (`_stat`, `_wfindfirst`, and `_wfindnext`) strictly inside `crates/al-hle/src/win64_os_ext/`, reusing existing VFS/stat/find helpers with zero duplicate exports and zero new external crates. Verified against the cached `qpdf-12.4.4-mingw64` dependency graph and live-tested two unmodified official prebuilt Windows x64 binaries (zero recompilation) under `al-run --exec <exe> --no-gpu` on Linux WSL:

- **`optipng.exe 7.9.1` (Zlib license, C, MinGW/MSVCRT):** Passed both `--version` and lossless `-o2` recompression on the first run (`exit_code=0`, `hle_errors=0`, `wx_violations=0`). Shrunk a deterministic uncompressed `128x128` RGB PNG from `49,348` B to `445` B (`99.10%` smaller) with a valid PNG signature, valid chunk CRCs, and 100% pixel-identical decoded RGB bytes.
- **`tokei-x86_64-pc-windows-msvc.exe v13.0.0-alpha.0` (MIT/Apache-2.0, Rust, MSVC):** Passed both `--version` and multi-threaded JSON code statistics (`-o json code_fixture`) across Rust, C, JSON, and Markdown files on the first run (`exit_code=0`, `hle_errors=0`, `wx_violations=0`). Line counts matched an independent Python counter across every language and total (`36` lines total).
- **`qpdf-12.4.4-mingw64` (`qpdf.exe` + `qpdf30.dll` + `libstdc++-6.dll`):** `_stat`, `_wfindfirst`, and `_wfindnext` are all resolved now. Probing `qpdf.exe --version` fails with only 1 remaining unresolved import across the whole dependency graph: out-of-scope `msvcrt.dll!__winitenv` (`crates/al-runtime/src/external_exec.rs`).

Also tested `tokei v12.1.2` (latest non-alpha release with a Windows binary) as a comparison. It panicked in Rust's older Windows stdlib with `fatal runtime error: assertion failed: key != 0` because `crates/al-hle/src/threading.rs:1142` (`tls_alloc`) starts returning TLS indices from `0`, whereas older Rust stdlib assumed slot `0` was already taken by the OS/CRT. That file is outside strict `win64_os_ext/` scope, so no edit was made there.

## HLE Changes (`crates/al-hle/src/win64_os_ext/`)

Audited all existing `msvcrt.dll` / `ucrtbase.dll` stat and find exports before adding anything to avoid duplicates:
- Already present: `_wstat` (`gui_apps_ext.rs`), `_stat64` (`ucrt_cli_ext.rs`), `_stat64i32` (`cli_batch17_ext.rs`), `_wstat64` (`crt_gdi_ext.rs`), `_wstat64i32` (`cli_batch8_ext.rs`), `_findfirst` and `_findnext` (`gui_apps_batch8.rs`), `_findfirst64` and `_findnext64` (`gui_apps_ext.rs`), `_findfirst64i32`, `_findnext64i32`, `_wfindfirst64`, `_wfindnext64`, and `_findclose` (`cli_batch9_ext.rs`), `_wfindfirst64i32` and `_wfindnext64i32` (`gui_apps_batch13.rs`).
- Added (zero duplicates):
  - **`crates/al-hle/src/win64_os_ext/gui_apps_ext.rs`:** Extracted shared private helper `stat32_write_for_path` (filling 36-byte `CrtStat32`, clamping `i32` timestamps and sizes, resolving through `st.vfs()`, and setting `errno = 0` on success / `2` on missing or empty path) and added `hle_stat` for `(MSVCRT_DLL | UCRTBASE_DLL, "_stat")` in both `classify_export` and `lookup_export`, reusing it in `hle_wstat`.
  - **`crates/al-hle/src/win64_os_ext/cli_batch9_ext.rs`:** Added `FindData32W` (`#[repr(C)]`, `struct _wfinddata32_t`, compile-time asserted `540` bytes: `attrib` at `0`, `time_create` at `4`, `time_access` at `8`, `time_write` at `12`, `size` at `16`, `name: [u16; 260]` at `20`), `write_wfind32_entry`, `hle_crt_wfindfirst`, and `hle_crt_wfindnext` wired for `(UCRTBASE_DLL | MSVCRT_DLL, "_wfindfirst" | "_wfindnext")`. Both reuse `collect_find_entries`, `next_find_handle`, and `find_handles` so `_findclose` releases their handles cleanly.

Added unit tests:
- `gui_apps_ext::tests::stat_resolves_files_dirs_and_validates_errors` (classification/lookup on `msvcrt.dll` and `ucrtbase.dll`, 36-byte `CrtStat32`, VFS-backed regular file and directory stats, size/mode/mtime checks, `errno=0`/`2`/`22` for valid, missing, empty, and null inputs).
- `cli_batch9_ext::tests::cli_batch9_wfind32_exports_classify_resolve_and_iterate` (`FindData32W` size and field offsets, classification/lookup on `msvcrt.dll` and `ucrtbase.dll`, VFS wildcard iteration including Unicode UTF-16 filename round-trip, directory attribute, invalid/null pointers, exhausted/invalid handle errors, and `_findclose` cleanup).

## Official Binaries

All downloads, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w101_669/`.

- `optipng-7.9.1-win64.zip` (`173,437` B, SourceForge official release): `cdc632c21e11b2e0ba6f87a0df632f810827267f263b655002a849d3f87b06b2`
- `tokei-v13-alpha0.exe` (`3,408,896` B, GitHub `XAMPPRocky/tokei` `v13.0.0-alpha.0`): `0ca5d37dad82dd8fd365e6853dfd278f964be52e56bed9c2b160bccf8220d492`
- `tokei.exe` (`3,282,944` B, GitHub `XAMPPRocky/tokei` `v12.1.2`, probe only): `b1d6c4b18f5fa238bd2c6e47caa65a7a3e4a1bd0de6df0b7c19c8083c941f57b`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `optipng.exe` | `7.9.1` | Zlib | `275,456` B | `de908e5ba742c4132f7628087ca40fe8588a681c9992ae136e1ceee83dcd8139` | 10 sections, 164 relocs, 2 TLS callbacks, 506 SEH, 89 imports (`hle=10 host=79 unresolved=0`) |
| `tokei-v13-alpha0.exe` | `13.0.0-alpha.0` | MIT/Apache-2.0 | `3,408,896` B | `0ca5d37dad82dd8fd365e6853dfd278f964be52e56bed9c2b160bccf8220d492` | 5 sections, 16,466 relocs, 1 TLS callback, 3,200 SEH, 105 imports (`hle=17 host=87 unresolved=0`) |

## Live Run Results (`al-run --exec <exe> --no-gpu`, `timeout 15s`)

Built `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`) from branch `entry669-m12-msvcrt-mingw-stat-wfind-and-prebuilt-optipng-tokei` (based on `adf5057`).

### `optipng.exe 7.9.1` (C, Zlib)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`crt_exit`) | `14` / `0` | `0` | `798.22 ms` | `OptiPNG version 7.9.1` (`libpng 1.6.48`, `zlib 1.3.1-optipng`) |
| `-o2 opt_copy.png` (`128x128` uncompressed RGB PNG) | `0` (`crt_exit`) | `554` / `0` | `0` | `478.83 ms` | `49,348 B -> 445 B` (`99.10%` smaller), valid PNG header `89504e470d0a1a0a`, valid chunk CRCs, `pixel_identical=True` |

### `tokei-v13-alpha0.exe` (Rust, MIT/Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `--version` | `0` (`ExitProcess`) | `145` / `0` | `0` | `1428.23 ms` | `tokei 13.0.0-alpha.0 compiled with serialization support: json, cbor, yaml` |
| `-o json code_fixture` (Rust, C, JSON, Markdown) | `0` (`ExitProcess`) | `14068` / `0` | `0` | `3992.44 ms` | Exact Python match: `C` (`code=8 comments=1 blanks=2`), `Json` (`5/0/0`), `Markdown` (`0/3/1`), `Rust` (`11/3/2`, 2 files), `Total` (`24/7/5`, `36` lines) |

### `qpdf-12.4.4-mingw64` Import Verification

- `qpdf30.dll` standalone: `DllMain` returned `0` (`hle_calls=108`, `hle_errors=0`, `wx_violations=0`). Remaining `130` unresolved imports are side-by-side symbols from `libstdc++-6.dll`/`libgcc_s_seh-1.dll`/`libwinpthread-1.dll`.
- `libstdc++-6.dll` standalone: `DllMain` returned `0` (`hle_calls=27`, `hle_errors=0`, `wx_violations=0`). Remaining `38` unresolved imports are side-by-side symbols from companion MinGW DLLs.
- `qpdf.exe --version` (full dependency graph): `1` unique unresolved import remaining across all 5 PE files: `msvcrt.dll!__winitenv`. `_stat`, `_wfindfirst`, and `_wfindnext` are confirmed resolved.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1101 passed; 0 failed; 1 ignored; 12.14s`)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed (`1 passed; 0 failed; 0.04s`)
  - `cargo run -p xtask -- policy`: passed (`1280` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
