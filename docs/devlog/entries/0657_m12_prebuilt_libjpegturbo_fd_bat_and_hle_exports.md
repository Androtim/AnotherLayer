# Entry #657: M12 Prebuilt `libjpeg-turbo` (C+SIMD), `fd.exe`, and `bat.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry657-m12-prebuilt-libjpegturbo-fd-bat-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Tested three unmodified official prebuilt Windows x64 binaries (zero recompilation) directly under `al-run --exec --no-gpu` on Linux WSL: `libjpeg-turbo 3.2.2` (`cjpeg.exe`, `djpeg.exe`, `jpegtran.exe`, `tjbench.exe`, `jpeg62.dll`, and `turbojpeg.dll`, BSD-3/IJG, C + x86_64 SIMD assembly), `fd.exe` (`sharkdp/fd v10.5.2`, MIT/Apache-2.0, Rust MSVC), and `bat.exe` (`sharkdp/bat v0.27.0`, MIT/Apache-2.0, Rust MSVC).

All three apps passed every end-to-end workload on the first run with zero HLE errors (`hle_errors=0`), zero W^X violations (`wx_violations=0`), and zero leaked COM objects (`live_com_leaked=0`). No missing Win32 or CRT HLE exports were encountered inside `crates/al-hle/src/win64_os_ext/`, so no runtime or HLE code edits were needed.

- **`libjpeg-turbo 3.2.2`:** Encoded a deterministic `640x480` RGB `.ppm` test image to progressive JPEG (`cjpeg.exe -quality 90 -progressive`, `19,849` B, 46.4x compression ratio) and decoded it back (`djpeg.exe`) with exact `640x480` dimensions and `48.13 dB` PSNR (above the `35 dB` threshold). Outputs under `JSIMD_FORCESSE2=1`, `JSIMD_FORCEAVX2=1`, and `JSIMD_FORCENONE=1` were all byte-identical (`19,849` B), confirming both the hardware SIMD assembly paths and the scalar C fallback work cleanly. Also verified `-dct float`, `-dct fast`, `-grayscale`, `jpegtran.exe -flip horizontal` (`54.24 dB` PSNR vs Python flip), `jpegtran.exe -rotate 90` (`480x640`), and `tjbench.exe` (`784.8` Mpixels/sec grayscale, `611.5` Mpixels/sec 4:2:0).
- **`fd.exe 10.5.2`:** Ran 7 multi-threaded parallel file search tests (`-j 4`, plus `-j 8`) across a 33-file directory tree with nested folders, `.gitignore`, a hidden file, and an empty directory. Every match set agreed 100% with host Python `os.walk` / `re` (extensions, regex filter `test|v[12]`, `--type f`, `--type d`, `--no-require-git`, `--hidden`, and `--max-depth 2`).
- **`bat.exe 0.27.0`:** Listed all 27 built-in themes, matched `sample.rs`, `sample.json` (including UTF-8 `Café`), and `sample.c` byte-for-byte in `--plain` mode, and produced ANSI 256-color syntax highlighting with Unicode box-drawing borders and line numbers under `--paging=never --color=always --decorations=always --style=numbers,grid` (364 to 608 ANSI SGR sequences per file). Also verified `--line-range 4:8` and stdin highlighting (`--language=rust -`).

Zero external crates were added. Only this devlog entry was added.

## Official Binaries

All downloads, fixtures, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w98_657/`. The official `libjpeg-turbo-3.2.2-vc-x64.exe` NSIS installer was extracted statically with `7z.exe` (never executed).

Release archive SHA-256 digests matched GitHub's published release digests:
- `libjpeg-turbo-3.2.2-vc-x64.exe` (`2,383,304` B): `840e57bcadd672694fdd7e5c1dee92b46a388a5c07d86cdd7189353ed1f4d702`
- `fd-v10.5.2-x86_64-pc-windows-msvc.zip` (`1,564,536` B): `7edac75ef96b7e9a01ebb251a21ee86ea365a09adcfb865f1ec3346a906153b6`
- `bat-v0.27.0-x86_64-pc-windows-msvc.zip` (`4,014,447` B): `3c0b0a9765bd4679de82a1f2772c522025eea5a1de5f7b97c6fa119c25721b1b`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `cjpeg.exe` | `3.2.2` | BSD-3/IJG | `185,344` B | `8a18d47a2ed2730d5722249118b1a0491efcaaae43f951f7c80c5f5cdbe9dd74` | 6 sections, 188 relocs, 0 TLS, 194 SEH, 82 imports (`jpeg62.dll` loaded dynamically) |
| `djpeg.exe` | `3.2.2` | BSD-3/IJG | `153,088` B | `0bf023191be0a71b5a43c4e721ed098b7e678ffbac87d1ccdbfa64727c42494d` | 6 sections, 188 relocs, 0 TLS, 166 SEH, 83 imports (`jpeg62.dll` loaded dynamically) |
| `jpegtran.exe` | `3.2.2` | BSD-3/IJG | `58,880` B | `2e096e7606b0d66f5ca520e20e136d778f747e17bcdddedf6518ac44a59d2eca` | 6 sections, 17 relocs, 0 TLS, 52 SEH, 75 imports |
| `tjbench.exe` | `3.2.2` | BSD-3/IJG | `250,880` B | `15eb22ab7fe042abdd2d1ecf498f6478081f7d64ebfdb929f09319ce1485b6fc` | 9 sections, 912 relocs, 0 TLS, 551 SEH, 110 imports |
| `jpeg62.dll` | `3.2.2` | BSD-3/IJG | `738,816` B | `4babc77702147038a39d0538581aa1b86052a938e6c05e1308750feae3fc9b37` | 6 sections, 317 relocs, 0 TLS, 666 SEH, 32 imports |
| `turbojpeg.dll` | `3.2.2` | BSD-3/IJG | `1,252,864` B | `37abadc03671f400b2b53eb8b9c3284b3354facf158169731ef19daa9ebdbc06` | 10 sections, 1,351 relocs, 0 TLS, 1,489 SEH, 76 imports |
| `fd.exe` | `10.5.2` | MIT/Apache-2.0 | `4,163,584` B | `2fe8ed92c57e0d1b3a84b66cf69ec8fac15330d0012147a64b4be521bbddfa83` | 6 sections, 10,001 relocs, 0 TLS, 8,017 SEH, 142 imports (`unresolved=0`) |
| `bat.exe` | `0.27.0` | MIT/Apache-2.0 | `8,411,136` B | `2bbc1d075854847671e92646fa3b8df65265683d82a4e0011dfbcd87e94b40f4` | 6 sections, 14,498 relocs, 0 TLS, 13,451 SEH, 166 imports (`unresolved=0`) |

## Live Run Results (`al-run --exec --no-gpu`, `timeout 15s`)

Built `al-run` in WSL from commit `21c1c34` (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`).

### `libjpeg-turbo 3.2.2`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cjpeg.exe -version` | `0` (`crt_exit`) | `17` / `0` | `0` | `369.83 ms` | `libjpeg-turbo version 3.2.2 (build 20261215)` |
| `cjpeg.exe -quality 90 -progressive` -> `djpeg.exe` | `0` / `0` | `49` / `0`, `41` / `0` | `0` | `536.02 ms` / `450.91 ms` | `P6 640x480`, `19,849` B JPEG (46.4x), PSNR `48.13 dB` |
| Same with `JSIMD_FORCENONE=1` | `0` / `0` | `51` / `0`, `43` / `0` | `0` | `396.98 ms` / `730.29 ms` | `P6 640x480`, `19,849` B JPEG, byte-identical to SIMD |
| Same with `JSIMD_FORCESSE2=1` / `JSIMD_FORCEAVX2=1` | `0` / `0` | - / `0` | `0` | - | Both byte-identical to default (`19,849` B) |
| `cjpeg.exe -quality 95 -dct float` -> `djpeg.exe -dct float` | `0` / `0` | `43` / `0`, `37` / `0` | `0` | `368.58 ms` / `438.12 ms` | `P6 640x480`, `31,949` B JPEG, PSNR `49.16 dB` |
| `cjpeg.exe -quality 75 -dct fast` -> `djpeg.exe -dct fast` | `0` / `0` | `43` / `0`, `37` / `0` | `0` | `383.39 ms` / `426.34 ms` | `P6 640x480`, `14,776` B JPEG, PSNR `43.64 dB` |
| `cjpeg.exe -quality 85 -grayscale` -> `djpeg.exe` | `0` / `0` | `35` / `0`, `29` / `0` | `0` | `339.16 ms` / `360.68 ms` | `P5 640x480`, `11,297` B JPEG, `307,200` B pixels |
| `jpegtran.exe -flip horizontal` -> `djpeg.exe` | `0` / `0` | `47` / `0` (jt) | `0` | `285.64 ms` (jt) | `640x480`, PSNR `54.24 dB` vs Python horizontal flip |
| `jpegtran.exe -rotate 90` -> `djpeg.exe` | `0` / `0` | `53` / `0` (jt) | `0` | `285.28 ms` (jt) | Exact rotated dimensions `480x640` |
| `tjbench.exe test_input.ppm 90 -quiet -warmup 0 -benchtime 0.1` | `0` (`ExitProcess`) | `26598` / `0` | `0` | `3122.87 ms` | GRAY: `784.8` / `773.5` Mpix/s; 4:2:0: `611.5` / `629.6` Mpix/s |

Note: In `cjpeg.exe` / `djpeg.exe` loader telemetry, `unresolved=18`/`19` counts the `jpeg62.dll` imports prior to dynamic loading (`dyn_load=1`); at runtime every call succeeded with `hle_errors=0`.

### `fd.exe 10.5.2`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `fd.exe --version` | `0` (`ExitProcess`) | `1542` / `0` | `0` | `2024.86 ms` | `fd 10.5.2` |
| `-j 4 -e rs --type f . fd_tree` | `0` (`ExitProcess`) | `10069` / `0` | `0` | `401.44 ms` | Exact match vs Python: `15/15` |
| `-j 4 --no-require-git -e rs --type f . fd_tree` | `0` (`ExitProcess`) | `10391` / `0` | `0` | `526.03 ms` | Exact match vs Python: `14/14` (excludes `build_out/`) |
| `-j 4 --no-ignore --type f test\|v[12] fd_tree` | `0` (`ExitProcess`) | `7768` / `0` | `0` | `448.93 ms` | Exact match vs Python: `6/6` |
| `-j 4 --no-require-git --type d . fd_tree` | `0` (`ExitProcess`) | `9432` / `0` | `0` | `545.05 ms` | Exact match vs Python: `19/19` |
| `-j 4 --hidden --no-ignore --type f hidden fd_tree` | `0` (`ExitProcess`) | `8604` / `0` | `0` | `467.11 ms` | Exact match vs Python: `1/1` (`.hidden_cfg.toml`) |
| `-j 4 -e json --type f . fd_tree` | `0` (`ExitProcess`) | `9909` / `0` | `0` | `445.65 ms` | Exact match vs Python: `3/3` |
| `-j 4 --no-require-git --type f --max-depth 2 . fd_tree` | `0` (`ExitProcess`) | `11097` / `0` | `0` | `778.71 ms` | Exact match vs Python: `13/13` |
| `-j 8 --no-require-git --type f -e rs . fd_tree` | `0` (`ExitProcess`) | `11975` / `0` | `0` | `286.25 ms` | `14` `.rs` files matched, `stderr=''` |

### `bat.exe 0.27.0`

| Workload | Exit | HLE Calls / Errors | W^X | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `bat.exe --version` | `0` (`ExitProcess`) | `1143` / `0` | `0` | `1810.19 ms` | `bat 0.27.0 (a1a7917)` |
| `bat.exe --list-themes` | `0` (`ExitProcess`) | `33046` / `0` | `0` | `536.29 ms` | `27` themes listed |
| `bat.exe --plain sample.rs` | `0` (`ExitProcess`) | `46045` / `0` | `0` | `2179.07 ms` | Exact byte-for-byte match (`28/28` lines) |
| `bat.exe --paging=never --color=always --decorations=always --style=numbers,grid sample.rs` | `0` (`ExitProcess`) | `100100` / `0` | `0` | `2125.08 ms` | `608` ANSI SGR sequences, grid + numbers `1..28` (`30` lines) |
| `bat.exe --plain sample.json` | `0` (`ExitProcess`) | `46050` / `0` | `0` | `1411.92 ms` | Exact byte-for-byte match (`29/29` lines), UTF-8 `Café` preserved |
| `bat.exe --paging=never --color=always --decorations=always --style=numbers,grid sample.json` | `0` (`ExitProcess`) | `80858` / `0` | `0` | `1962.97 ms` | `506` ANSI SGR sequences, grid + numbers `1..29` (`31` lines) |
| `bat.exe --plain sample.c` | `0` (`ExitProcess`) | `46000` / `0` | `0` | `2178.78 ms` | Exact byte-for-byte match (`19/19` lines) |
| `bat.exe --paging=never --color=always --decorations=always --style=numbers,grid sample.c` | `0` (`ExitProcess`) | `96571` / `0` | `0` | `2269.21 ms` | `364` ANSI SGR sequences, grid + numbers `1..19` (`21` lines) |
| `bat.exe --paging=never --color=always --decorations=always --style=numbers,grid --line-range 4:8 sample.rs` | `0` (`ExitProcess`) | - / `0` | `0` | - | Exact lines `4..8` with Unicode grid (`7` lines) |
| `bat.exe --paging=never --color=always --decorations=always --style=numbers,grid --language=rust -` (stdin) | `0` (`ExitProcess`) | `79650` / `0` | `0` | `378.42 ms` | ANSI color output present, highlighted `add` |

### Observations

- Standard `bat.exe` behavior suppresses `numbers`/`grid` decorations when stdout is redirected to a non-TTY pipe unless `--decorations=always` is passed; `--color=always` alone still emitted `492` ANSI SGR sequences for `sample.rs`.
- `bat.exe` performs roughly `46,000` to `100,100` `kernel32.dll` HLE calls per file highlighting run (yet completes in `0.38 s` to `2.27 s` with zero errors). Not investigated further because no correctness issue appeared and code changes were not needed.
- Standard `fd.exe` behavior ignores `.gitignore` outside a Git repository unless `--no-require-git` is passed.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1092 passed; 0 failed; 1 ignored; 12.08s`)
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed (`1 passed; 0 failed; 0.04s`)
  - `cargo run -p xtask -- policy`: passed (`1264` files scanned)
  - `cargo run -p xtask -- devlog-check`: passed (`48` progress/trace files validated)
