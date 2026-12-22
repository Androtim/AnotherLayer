# Entry #613: M12 Official Prebuilt Win64 Apps (`sqlite3`, `zstd`, `magick`)

**Date:** 2026-12-22
**Branch:** `entry613-m12-prebuilt-sqlite3-zstd-imagemagick`
**Milestone:** M12 (App Compatibility)

## Summary

Wave 88 ran three unmodified official prebuilt Windows x86_64 C/C++ release binaries directly under `al-run --exec` on Linux with zero recompilation and zero source patching. All downloads, working files, trace JSONs, and rendered images stayed under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w88_613/`:

| Tool | Release | License | Binary Size | SHA-256 | PE64 Stats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sqlite3.exe` | `3.55.0` | Public Domain | 4.19 MiB | `12fcfacba589ec810d824688074c7b5065e0f117378fc5a50a3816a9dc158b18` | 9 sections, 3,676 relocs, 11,132 SEH entries, 147 imports (`unresolved=0`) |
| `zstd.exe` | `v1.6.0` | BSD-3-Clause | 1.48 MiB | `9bcb7c177aeac2cac5855683281af2dad59485bb45a43bea1e7716684ae2b408` | 10 sections, 572 relocs, 1,133 SEH entries, 113 imports (`unresolved=0`) |
| `magick.exe` | `7.1.2-38` Q16 x64 | Apache-2.0 | 31.37 MiB | `593f5ecd3504f5f4a2deab65c3cb63df7924937946c7861f838ba9a685540588` | 8 sections, 31,882 relocs, 3 TLS callbacks, 83,532 SEH entries, 459 imports (`unresolved=0` after fix) |

Both `sqlite3.exe` and `zstd.exe` worked out of the box on the first try with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`. ImageMagick (`magick.exe`) surfaced 46 missing imports across 6 DLLs, most notably Microsoft's OpenMP runtime (`VCOMP140.DLL`). Adding `crates/al-hle/src/win64_os_ext/human_cpp_batch6.rs` resolved all 46 imports, and every ImageMagick command then passed with `exit_code=0`, `hle_errors=0`, and visually crisp output PNGs.

## Workload Results

### 1. `sqlite3.exe` (`3.55.0`, official `sqlite-tools-win-x64-3550000.zip`)

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | `3.55.0 2026-12-07 14:18:39 ... (64-bit)`; `212` HLE calls, `1477.87ms` |
| Create DB, FTS5, JOIN/GROUP BY, `.backup`, `PRAGMA integrity_check`, `VACUUM` | PASS (`exit_code=0`) | `ROW_COUNTS|5|8|8`, `GROUP_BY|UK|4|95.25`, `GROUP_BY|USA|4|94.25`, FTS5 matched rows 1 & 5, `ok`; `19,258` HLE calls, `8657.12ms` |
| Reopen `main.db` (second `al-run`) | PASS (`exit_code=0`) | `REOPEN_AUTHORS|5`, `REOPEN_ARTICLES|8`, FTS5 matched rows 2 & 3, `ok`; `7,679` HLE calls, `905.78ms` |
| Reopen `backup.db` (third `al-run`) | PASS (`exit_code=0`) | Identical row counts, FTS5 hits, and `ok`; `7,679` HLE calls, `5941.11ms` |
| `PRAGMA journal_mode = WAL` + insert + FTS5 rebuild + `integrity_check` | PASS (`exit_code=0`) | Reported `wal`, `ok`, `WAL_COUNT|9`; `8,846` HLE calls, `5697.03ms` |
| Reopen WAL-modified `main.db` | PASS (`exit_code=0`) | Reported `AFTER_WAL|9` and `Volume Four`; `5,673` HLE calls, `3155.36ms` |

### 2. `zstd.exe` (`v1.6.0`, official `meta/zstd` `zstd-v1.6.0-win64.zip`)

Input was a deterministic 4 MiB (`4,194,304` bytes) structured binary file (`input_4m.bin`, SHA-256 `3f78120bacb71f3d9c8785bcabf6216be349b276bfe4ddca2539362ab23d971e`).

| Command | Result | Details |
| :--- | :--- | :--- |
| `--version` | PASS (`exit_code=0`) | `Zstandard CLI (64-bit) v1.6.0, by Yann Collet`; `24` HLE calls, `196.47ms` |
| `-3 -f -o out_l3.zst input_4m.bin` | PASS (`exit_code=0`) | Compressed `4.00 MiB => 1.20 MiB` (`29.88%`); `139` HLE calls, `470.18ms` |
| `-d -f -o dec_l3.bin out_l3.zst` | PASS (`exit_code=0`) | Decompressed `4,194,304` bytes; exact SHA-256 match |
| `-12 -T2 -f -o out_l12_t2.zst input_4m.bin` | PASS (`exit_code=0`) | Compressed `4.00 MiB => 1.16 MiB` (`28.96%`); `123` HLE calls, `492.77ms` |
| `-d -f -o dec_l12_t2.bin out_l12_t2.zst` | PASS (`exit_code=0`) | Decompressed `4,194,304` bytes; exact SHA-256 match |
| `-t out_l3.zst out_l12_t2.zst` | PASS (`exit_code=0`) | Verified `2 files decompressed : 8388608 bytes total`; `594` HLE calls, `329.99ms` |

### 3. `magick.exe` (`7.1.2-38` Q16 x64, official `ImageMagick-7.1.2-38-portable-Q16-x64.7z`)

| Command | Result | Details |
| :--- | :--- | :--- |
| `-version` | PASS (`exit_code=0`) | `ImageMagick 7.1.2-38 Q16 x64 66f4398:20261213`, OpenMP(2.0); `587` `VCOMP140.DLL` calls, `697.41ms` |
| Multi-shape/gradient canvas PNG (`canvas_raw.png`) | PASS (`exit_code=0`) | `640x420` 16-bit sRGB PNG (`32,490` B); `20,530` `VCOMP140.DLL` calls, `762.20ms` |
| Resize 50% + Gaussian blur + border + composite (`canvas_fx.png`) | PASS (`exit_code=0`) | `660x440` 16-bit sRGB PNG (`91,146` B); `23,790` `VCOMP140.DLL` calls, `920.61ms` |
| PNG to JPEG (`step1.jpg`, quality 92) | PASS (`exit_code=0`) | `660x440` 8-bit sRGB JPEG (`45,247` B); `7,639` `VCOMP140.DLL` calls, `722.07ms` |
| JPEG to BMP (`step2.bmp`) | PASS (`exit_code=0`) | `660x440` 8-bit sRGB BMP (`871,338` B); `5,883` `VCOMP140.DLL` calls, `742.37ms` |
| BMP to PNG (`roundtrip.png`) | PASS (`exit_code=0`) | `660x440` 8-bit sRGB PNG (`50,175` B); `8,298` `VCOMP140.DLL` calls, `733.13ms` |
| `identify` on all 5 outputs | PASS (`exit_code=0`) | All 5 files reported expected format, bit depth, and dimensions; `18,233` `VCOMP140.DLL` calls |

Visual inspection of `canvas_raw.png`, `canvas_fx.png`, and `roundtrip.png` via `read_file` confirmed clean blue gradient shading, crisp amber banner, white circle, emerald triangle, red rounded rectangle, bottom rule, white outer border, and properly blurred SouthEast inset composite with zero skipped rows or color-channel artifacts.

## Code Changes

Added `crates/al-hle/src/win64_os_ext/human_cpp_batch6.rs` and wired it into `crates/al-hle/src/win64_os_ext/mod.rs` (zero external crates, zero edits outside `crates/al-hle/src/win64_os_ext/`):

- **`VCOMP140.DLL` (23 exports):** Pure-Rust single-threaded OpenMP runtime (`_vcomp_fork` forwarding up to 16 arguments, `_vcomp_for_static_simple_init`, `_vcomp_for_static_simple_init_i8`, `_vcomp_for_static_init_i8` verified against `magick.exe` disassembly so `p_loops` returns total iterations and `p_iter_step` returns step, thread-local `_vcomp_for_dynamic_init`/`_next` and `_i8` variants, `_vcomp_atomic_add_i4`/`_i8`, `_vcomp_reduction_r8`, locks, critical sections, barrier, and `omp_get_*` helpers).
- **`GDI32.dll` (13 exports):** `CreateDCA`, DC graphics mode (`GetGraphicsMode`/`SetGraphicsMode`), 2D `XFORM` world transforms (`GetWorldTransform`/`SetWorldTransform`/`ModifyWorldTransform`), `GetClipBox`, `ExtSelectClipRgn`, `ExtCreateRegion`, `GetFontUnicodeRanges`, `GetGlyphIndicesW`, and `GetGlyphOutlineA`/`W`.
- **`gdiplus.dll` (5 exports):** `GdipGetImageHorizontalResolution`, `GdipGetImageVerticalResolution`, `GdipLoadImageFromFileICM` (delegating to `gdiplus_vec`), `GdipBitmapLockBits`, and `GdipBitmapUnlockBits`.
- **`ADVAPI32.dll` (3 exports):** `RegisterEventSourceA`, `ReportEventA`, and `RegLoadMUIStringW`.
- **`USER32.dll` (1 export):** `EnumDisplayDevicesA`.
- **`urlmon.dll` (1 export):** `URLDownloadToFileA` (sandboxed offline return `INET_E_DOWNLOAD_FAILURE`).

Unit tests added inside `human_cpp_batch6.rs` verify OpenMP loops/atomics/reductions/`_vcomp_fork`, GDI transforms, `EnumDisplayDevicesA`, `GetFontUnicodeRanges`, offline `URLDownloadToFileA`, and export lookup/classification while holding `lock_global_os_ext_for_test()`.

## Verification

- WSL `cargo fmt --all -- --check`: passed
- WSL `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed
- WSL `cargo test -p al-hle --lib -q`: passed
- WSL `cargo run -p xtask -- policy`: passed
- WSL `cargo run -p xtask -- devlog-check`: passed
- `canvas_raw.png`, `canvas_fx.png`, and `roundtrip.png` visually inspected via `read_file`
