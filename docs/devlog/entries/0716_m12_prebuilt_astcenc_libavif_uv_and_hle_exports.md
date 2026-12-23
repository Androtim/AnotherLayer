# Entry #716: M12 Prebuilt `astcenc`, `avifenc`/`avifdec`, and `uv.exe` on Linux

**Date:** 2026-12-23
**Branch:** `entry716-m12-prebuilt-astcenc-libavif-uv-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-tested three unmodified official prebuilt Windows x64 open-source toolchains (zero recompilation, zero new external crates, permissive licenses) under `al-run --exec <exe> --no-gpu` on Linux WSL: `ARM-software/astc-encoder` `5.7.1` (`Apache-2.0`, C++ MSVC SIMD), `AOMediaCodec/libavif` `v1.4.2` (`BSD-2-Clause`, C/C++ MSVC), and `astral-sh/uv` `0.14.0` (`Apache-2.0`/`MIT`, Rust MSVC).

All five tested executables resolved `100.0%` of their PE64 imports (`unresolved=0`) out of the box, with no new HLE exports needed under `crates/al-hle/src/win64_os_ext/`. Across all `39` live executions, every single trace recorded `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`:

- **`ARM-software/astc-encoder` `5.7.1` (`Apache-2.0`, C++ MSVC, `astcenc-sse4.1.exe` and `astcenc-avx2.exe`):** Both binaries resolved `104/104` imports (`hle=17`, `host=86`, `hle_stubbed=1`, `unresolved=0`). Passed `-version`, 4-thread `4x4` LDR compression (`-cl fixtures/tex_128.png ... 4x4 -medium -j 4`), and decompression back to PNG (`-dl`). Both SSE4.1 and AVX2 produced bit-identical `16,400` B `.astc` files with valid magic `0x5CA1AB13`, `4x4x1` block dimensions, and `128x128x1` image dimensions. Decompressed RGBA PNGs matched the source at `PSNR=57.53 dB`, `SSIM=0.99950`, and `max_diff=1`. The AVX2 build ran coding nearly twice as fast (`0.0052 s`, `3.1768 MT/s`) as SSE4.1 (`0.0096 s`, `1.7152 MT/s`).
- **`AOMediaCodec/libavif` `v1.4.2` (`BSD-2-Clause`, C/C++ MSVC, `avifenc.exe` and `avifdec.exe`):** `avifenc.exe` resolved `129/129` imports (`hle=11`, `host=118`, `hle_stubbed=0`, `unresolved=0`) and `avifdec.exe` resolved `124/124` imports (`hle=11`, `host=113`, `hle_stubbed=0`, `unresolved=0`). Both reported bundled `dav1d 1.5.3`, `aom 3.14.1`, and `libyuv 1924`. Lossy encoding (`--speed 8 --jobs 4`) and 24-thread `dav1d` decoding produced a valid `1,382` B ISOBMFF `ftyp` `avif` file (`compat=['avif', 'mif1', 'miaf', 'MA1A']`) and reconstructed `128x128` PNG at `RGB PSNR=43.19 dB`, `SSIM=0.99596`, and `max_diff=12`. Lossless encoding (`--lossless --jobs 4`) and decoding produced a `749` B AVIF file whose decoded RGB output matched the source byte for byte (`diff_bytes=0`, `max_diff=0` across all `49,152` RGB bytes).
- **`astral-sh/uv` `0.14.0` (`Apache-2.0`/`MIT`, Rust MSVC, `uv.exe`):** Resolved `259/259` imports (`hle=34`, `host=221`, `hle_stubbed=4`, `unresolved=0`, `4` TLS callbacks, `33,770` SEH entries, `5,917,041` decoded instructions). Passed `--version`, `self version`, `--help`, `help lock`, `cache dir --offline`, `cache size` (`1068` B after `9,659` HLE calls), `cache prune --offline`, `python dir`, `tool dir`, `python list --only-installed --offline`, `workspace dir` (`D:\`), `version --offline`, `version --short`, `version --offline --bump minor --dry-run`, and `version --offline --bump patch --frozen` (rewrote `pyproject.toml` from `0.1.0` to `0.1.1`, confirmed by a subsequent `version --short`). Commands requiring an installed Windows Python interpreter (`init`, `lock`, `tree`, `export`, `pip compile`, `pip list`, and un-frozen `version --bump patch`) exited cleanly with code `2` and expected offline diagnostic messages, still recording zero HLE errors or faults.

## Official Binaries

All downloaded archives, extracted binaries, fixtures, scripts, logs, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w113_716/`.

- `astcenc-5.7.1-windows-x64.zip` (`5.7.1`, `1,661,795` B): `117ed7cc2b0cc4f3d5774eaa1bde3a2ba75695c2f490e84e4a08d1726c963db8`
  - `https://github.com/ARM-software/astc-encoder/releases/download/5.7.1/astcenc-5.7.1-windows-x64.zip`
- `windows-artifacts.zip` (`v1.4.2`, `15,810,507` B): `cb2d9fea43dcbab1d0707e3b37eb7b08070ad2fb60a2c188c39ec12382c0484a`
  - `https://github.com/AOMediaCodec/libavif/releases/download/v1.4.2/windows-artifacts.zip`
- `uv-x86_64-pc-windows-msvc.zip` (`0.14.0`, `15,809,813` B): `4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f` (matches official `.sha256` sidecar)
  - `https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `astcenc-sse4.1.exe` | `5.7.1` | Apache-2.0 | `1,070,120` B | `94211fdf11be536a0fff8415d3b128327a7c3b3877f2436476d967303a4372dc` | 9 sections, 21 reloc blocks / 1,494 entries, 28 B TLS (0 callbacks), 1,639 SEH, 183,857 insns, 104 imports (1 DLL, `104/104`, `hle_stubbed=1`) |
| `astcenc-avx2.exe` | `5.7.1` | Apache-2.0 | `1,145,384` B | `7fd10738a6ec864b8d5615228c5e918c172f128ceec2ec65288c2dbf6c07ee46` | 9 sections, 21 reloc blocks / 1,492 entries, 28 B TLS (0 callbacks), 1,639 SEH, 196,563 insns, 104 imports (1 DLL, `104/104`, `hle_stubbed=1`) |
| `avifenc.exe` | `v1.4.2` | BSD-2-Clause | `12,408,832` B | `42312321ed9f715987cb3623292eaedc778970b45efb9b1de62ce795f61991a0` | 6 sections, 581 reloc blocks / 8,794 entries, 12 B TLS (0 callbacks), 10,468 SEH, 1,072,259 insns, 129 imports (12 DLLs, `129/129`, `hle_stubbed=0`) |
| `avifdec.exe` | `v1.4.2` | BSD-2-Clause | `12,314,624` B | `a03664ddffb9d847eb484af6ceeffce96e03d641da5c577d26662487dee689f2` | 6 sections, 581 reloc blocks / 8,784 entries, 12 B TLS (0 callbacks), 10,360 SEH, 1,056,366 insns, 124 imports (11 DLLs, `124/124`, `hle_stubbed=0`) |
| `uv.exe` | `0.14.0` | Apache-2.0 / MIT | `33,031,472` B | `6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646` | 7 sections, 537 reloc blocks / 57,486 entries, 737 B TLS (4 callbacks), 33,770 SEH, 5,917,041 insns, 259 imports (14 DLLs, `259/259`, `hle_stubbed=4`) |

## HLE Status

No edits were required in `crates/al-hle/src/win64_os_ext/`:

- Static import inspection showed `unresolved=0` across all five binaries (`astcenc-sse4.1.exe` `104/104`, `astcenc-avx2.exe` `104/104`, `avifenc.exe` `129/129`, `avifdec.exe` `124/124`, `uv.exe` `259/259`).
- None of the statically stubbed imports (`1` in `KERNEL32.dll` for `astcenc`, `1` in `advapi32.dll` and `3` in `kernel32.dll` for `uv.exe`) were hit at runtime: every one of the `39` JSON traces recorded `import_calls_stubbed=0`, `import_calls_unhandled=0`, `error_count=0`, `fault_count=0`, and `rows_lost=0`.
- During `uv.exe` runs, `al-run` maps the process working directory to `D:\`. One initial `pip compile` test used `../../fixtures/empty_reqs.in`, which walked above `D:\` and reported file not found; copying the file into the project directory resolved the path cleanly so `uv.exe` parsed the file and reported the expected empty-requirements warning before stopping on missing Python.

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry716-m12-prebuilt-astcenc-libavif-uv-and-hle-exports` (branched from `89d7447`). Every run reported `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

### `ARM-software/astc-encoder` `5.7.1` (C++ MSVC SIMD, Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `astcenc-sse4.1.exe -version` | `0` (`ExitProcess`) | `64` / `0` | `0` | `335.67ms` | `astcenc v5.7.1, 64-bit sse4.1+popcnt` |
| `astcenc-sse4.1.exe -cl fixtures/tex_128.png out/astc/tex_128_sse41.astc 4x4 -medium -j 4` | `0` (`ExitProcess`) | `519` / `0` | `0` | `193.75ms` | `16,400` B `.astc`, coding `0.0096 s` (`1.7152 MT/s`) |
| `astcenc-sse4.1.exe -dl out/astc/tex_128_sse41.astc out/astc/tex_128_sse41_dec.png` | `0` (`ExitProcess`) | `536` / `0` | `0` | `201.02ms` | `128x128` PNG, `PSNR=57.53 dB`, `SSIM=0.99950`, `max_diff=1` |
| `astcenc-avx2.exe -version` | `0` (`ExitProcess`) | `64` / `0` | `0` | `137.97ms` | `astcenc v5.7.1, 64-bit avx2+popcnt+f16c` |
| `astcenc-avx2.exe -cl fixtures/tex_128.png out/astc/tex_128_avx2.astc 4x4 -medium -j 4` | `0` (`ExitProcess`) | `527` / `0` | `0` | `187.30ms` | Bit-identical `16,400` B `.astc`, coding `0.0052 s` (`3.1768 MT/s`) |
| `astcenc-avx2.exe -dl out/astc/tex_128_avx2.astc out/astc/tex_128_avx2_dec.png` | `0` (`ExitProcess`) | `536` / `0` | `0` | `199.18ms` | Bit-identical `128x128` PNG, `PSNR=57.53 dB`, `SSIM=0.99950`, `max_diff=1` |

### `AOMediaCodec/libavif` `v1.4.2` (C/C++ MSVC, BSD-2-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `avifenc.exe --version` | `0` (`crt_exit`) | `8` / `0` | `0` | `216.48ms` | `1.4.2 (dav1d 1.5.3, aom 3.14.1, libyuv 1924)` |
| `avifdec.exe --version` | `0` (`crt_exit`) | `6` / `0` | `0` | `211.96ms` | `1.4.2 (dav1d 1.5.3, aom 3.14.1, libyuv 1924)` |
| `avifenc.exe --speed 8 --jobs 4 fixtures/tex_128.png out/avif/tex_128.avif` | `0` (`crt_exit`) | `1,824` / `0` | `0` | `286.64ms` | `1,382` B AVIF (`ftyp` `avif`), 4 threads |
| `avifdec.exe out/avif/tex_128.avif out/avif/tex_128_dec.png` | `0` (`crt_exit`) | `523` / `0` | `0` | `309.34ms` | 24 `dav1d` threads, `RGB PSNR=43.19 dB`, `SSIM=0.99596`, `max_diff=12` |
| `avifenc.exe --lossless --jobs 4 fixtures/tex_128.png out/avif/tex_128_lossless.avif` | `0` (`crt_exit`) | `2,682` / `0` | `0` | `347.69ms` | `749` B lossless AVIF (`ftyp` `avif`), 4 threads |
| `avifdec.exe out/avif/tex_128_lossless.avif out/avif/tex_128_lossless_dec.png` | `0` (`crt_exit`) | `516` / `0` | `0` | `334.26ms` | Exact RGB match (`diff_bytes=0`, `max_diff=0`) |

### `astral-sh/uv` `0.14.0` (Rust MSVC, Apache-2.0 / MIT)

All `uv.exe` runs used `UV_OFFLINE=1`, `UV_NO_CONFIG=1`, and `UV_CACHE_DIR=/mnt/d/AnotherLayer-cache/wsl-test-apps/w113_716/out/uv/cache` (zero network access).

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `uv.exe --version` | `0` (`ExitProcess`) | `630` / `0` | `0` | `632.86ms` | `uv 0.14.0 (5fa93ac02 2026-12-17 x86_64-pc-windows-msvc)` |
| `uv.exe self version` | `0` (`ExitProcess`) | `892` / `0` | `0` | `769.37ms` | `uv 0.14.0 (5fa93ac02 2026-12-17 x86_64-pc-windows-msvc)` |
| `uv.exe --help` | `0` (`ExitProcess`) | `687` / `0` | `0` | `746.94ms` | Printed full CLI command index |
| `uv.exe help lock` | `0` (`ExitProcess`) | `1,505` / `0` | `0` | `736.28ms` | Printed `lock` subcommand help |
| `uv.exe cache dir --offline` | `0` (`ExitProcess`) | `856` / `0` | `0` | `1,351.20ms` | Printed cache path matching `UV_CACHE_DIR` |
| `uv.exe cache size` | `0` (`ExitProcess`) | `9,659` / `0` | `0` | `863.48ms` | Printed `1068` B |
| `uv.exe cache prune --offline` | `0` (`ExitProcess`) | `901` / `0` | `0` | `966.89ms` | `No unused entries found` |
| `uv.exe python dir` | `0` (`ExitProcess`) | `873` / `0` | `0` | `679.47ms` | `C:\Users\AnotherLayer\AppData\Roaming\uv\python` |
| `uv.exe tool dir` | `0` (`ExitProcess`) | `885` / `0` | `0` | `697.79ms` | `C:\Users\AnotherLayer\AppData\Roaming\uv\tools` |
| `uv.exe python list --only-installed --offline` | `0` (`ExitProcess`) | `2,531` / `0` | `0` | `860.99ms` | Clean empty listing (no Windows Python installed) |
| `uv.exe workspace dir` | `0` (`ExitProcess`) | `929` / `0` | `0` | `713.12ms` | Printed `D:\` |
| `uv.exe version --offline` | `0` (`ExitProcess`) | `945` / `0` | `0` | `793.69ms` | `al-offline-demo 0.1.0` |
| `uv.exe version --short` | `0` (`ExitProcess`) | `949` / `0` | `0` | `735.73ms` | `0.1.0` |
| `uv.exe version --offline --bump minor --dry-run` | `0` (`ExitProcess`) | `972` / `0` | `0` | `742.64ms` | `al-offline-demo 0.1.0 => 0.2.0` |
| `uv.exe version --offline --bump patch --frozen` | `0` (`ExitProcess`) | `1,012` / `0` | `0` | `2,848.18ms` | `al-offline-demo 0.1.0 => 0.1.1` (updated `pyproject.toml`) |
| `uv.exe version --short` (post-bump) | `0` (`ExitProcess`) | `948` / `0` | `0` | `916.25ms` | `0.1.1` |
| `uv.exe init --no-workspace --no-pin-python --bare --name al-offline-demo demo_proj` | `2` (`ExitProcess`) | `1,399` / `0` | `0` | `877.11ms` | Expected offline exit: no Windows Python interpreter present |
| `uv.exe lock --offline` | `2` (`ExitProcess`) | `1,395` / `0` | `0` | `804.15ms` | Expected offline exit: no Windows Python `>=3.11` interpreter |
| `uv.exe tree --offline` | `2` (`ExitProcess`) | `1,393` / `0` | `0` | `843.31ms` | Expected offline exit: no Windows Python `>=3.11` interpreter |
| `uv.exe export --offline --no-hashes --no-header -o exported.txt` | `2` (`ExitProcess`) | `1,398` / `0` | `0` | `815.98ms` | Expected offline exit: no Windows Python `>=3.11` interpreter |
| `uv.exe pip compile --offline --no-header empty_reqs.in -o reqs_out.txt` | `2` (`ExitProcess`) | `1,115` / `0` | `0` | `1,754.89ms` | Parsed empty file with warning, stopped on missing Python |
| `uv.exe pip list --offline` | `2` (`ExitProcess`) | `1,076` / `0` | `0` | `1,519.28ms` | Expected offline exit: no venv or system Python |

## Fixture & Output SHA-256 Hashes

### Fixtures
- `fixtures/tex_128.png` (`21,882` B, `128x128` 8-bit RGBA, reused from `w107_692/fixtures/`): `2390ed22b31368527ab5d8c26cbefdeab31621411c1e4f9cc2c0c05e4efe23c7`
- `fixtures/empty_reqs.in` (`34` B): `9a249353a8c1b51255da80c705d0559b03f41bd9044ed2ae6a6bce565a95a40f`

### Outputs
- `out/astc/tex_128_sse41.astc` (`16,400` B): `8ea86872b66aa9c6de559d37ee437104c4347cc07bc0a693652517146e993b28`
- `out/astc/tex_128_sse41_dec.png` (`1,187` B): `e3f70b183dbaf7e790c4a35bb18056dc3d778cd0cfbf02337c59c9d1c6ce3b79`
- `out/astc/tex_128_avx2.astc` (`16,400` B): `8ea86872b66aa9c6de559d37ee437104c4347cc07bc0a693652517146e993b28`
- `out/astc/tex_128_avx2_dec.png` (`1,187` B): `e3f70b183dbaf7e790c4a35bb18056dc3d778cd0cfbf02337c59c9d1c6ce3b79`
- `out/avif/tex_128.avif` (`1,382` B): `5be87d07f5b34c858dd7fe9b30e4a4d58fbcab0ec67a55797df2660b99828b6a`
- `out/avif/tex_128_dec.png` (`12,046` B): `c38dcaa5885c7d56977b4b0a18c5663b15a7e038297f35ae4a73de41321c7bad`
- `out/avif/tex_128_lossless.avif` (`749` B): `04bae85387cfb7d4a4d4eacbf9f64fbc9eae2f34dfac9dce04a3d4b84cfe47dd`
- `out/avif/tex_128_lossless_dec.png` (`493` B): `2b5d7768a589e1f45c9c9fd69bf985bc93f17499829567e1b02a9f83a85a8fe9`
- `out/uv/demo_proj/pyproject.toml` (`98` B, post-bump `0.1.1`): `df5fa3a19989a0ffa10befeed49207e804c2dfe63d899b75d34475fc5c250860`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `1m 06s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo run -p xtask -- policy`: `PASS (1347 files scanned under /mnt/d/AnotherLayer-wt-716)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-716)`.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings; `2m 04s`).
  - `cargo test -p al-hle -j 2 --lib -q`: passed (`1168 passed; 0 failed; 1 ignored; 11.75s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.03s`).
