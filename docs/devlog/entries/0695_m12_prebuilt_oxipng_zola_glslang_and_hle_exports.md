# Entry #695: M12 Prebuilt `oxipng`, `zola`, and `glslang` on Linux plus 5 `MSVCP140` Exports and `std::ofstream` Output Fixes

**Date:** 2026-12-23
**Branch:** `entry695-m12-prebuilt-oxipng-zola-glslang-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and executed three unmodified official prebuilt Windows x64 open-source binaries (zero recompilation, zero new external crates) under `al-run --exec <exe> --no-gpu` on Linux WSL: `oxipng/oxipng` `v10.2.1` (`MIT`, Rust MSVC), `getzola/zola` `v0.23.6` (`MIT`, Rust MSVC), and `KhronosGroup/glslang` `16.7.0` (`BSD-3-Clause` / `Apache-2.0`, C++ MSVC).

All three suites passed every end-to-end workload with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, and `rows_lost=0`, and every generated output passed independent pure-Python verification:

- **`oxipng/oxipng` `v10.2.1` (`MIT`, Rust MSVC, `991,744` B):** Resolved `94/94` Linux HLE imports (`unresolved=0`) out of the box. `oxipng.exe --version` printed `oxipng 10.2.1`, and `oxipng.exe -o 4` compressed a deterministic uncompressed `128x128` RGBA PNG fixture from `65,737` B to `733` B (`98.88%` saved) with valid PNG signature, CRCs, chunks (`IHDR`, `IDAT`, `IEND`), and 100% pixel-identical decoded RGBA bytes (`65,536` B, SHA-256 `d386c7500dca1380acfe6300ba6860e6287257cffd1fc3a29e3bc5e341fc6ca2`).
- **`getzola/zola` `v0.23.6` (`MIT`, Rust MSVC, `52,891,136` B):** Resolved `273/273` Linux HLE imports (`unresolved=0`) out of the box. `zola.exe --version` printed `zola 0.23.6`, and `zola.exe build` compiled a multi-page site fixture (`config.toml`, `content/_index.md`, `content/post.md`, `templates/index.html`, `templates/page.html`, `sass/style.scss`) into `public/index.html` (`430` B), `public/post/index.html` (`524` B), `public/style.css` (`82` B), `public/sitemap.xml` (`285` B), plus `404.html` and `robots.txt` in `335ms`.
- **`KhronosGroup/glslang` `16.7.0` (`BSD-3-Clause` / `Apache-2.0`, C++ MSVC, `5,184,512` B):** Initially missed `5` `MSVCP140.dll` exports (`237/242` resolved), then opened 0-byte `.spv` files because `?_Fiopen` was stubbed and `basic_ostream::write` / `basic_streambuf::xsputn`/`sputn`/`sputc` dropped non-std `std::ofstream` writes. After implementing the 5 exports, wiring narrow `_Fiopen` to `crt_gdi_ext::hle_crt_fopen_s`, and implementing real MSVC x64 `streambuf` buffering plus `overflow`/`xsputn` dispatch inside `crates/al-hle/src/win64_os_ext/`, `glslang.exe` reached `242/242` resolved imports (`unresolved=0`). `--version`, GLSL vertex (`tri.vert.spv`, `1,220` B, `305` words, `71` insns), GLSL fragment (`tri.frag.spv`, `760` B, `190` words, `45` insns), and HLSL compute (`scale.comp.spv`, `1,248` B, `312` words, `77` insns) all exited `0` with exact `0x07230203` SPIR-V magic, 4-byte alignment, and valid instruction streams.

## Official Binaries

All downloads, fixtures, inspection logs, trace JSONs, verification scripts, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w108_695/`.

- `oxipng-10.2.1-x86_64-pc-windows-msvc.zip` (`v10.2.1`, `497,302` B): `7e940f83ee46874b73f53031f96a15834cb70b220af27391fb06fe7b4dd798e1`
  - `https://github.com/oxipng/oxipng/releases/download/v10.2.1/oxipng-10.2.1-x86_64-pc-windows-msvc.zip`
- `zola-v0.23.6-x86_64-pc-windows-msvc.zip` (`v0.23.6`, `17,092,134` B): `79179284f816febc281adbedb27189806cf22f83e8be4d0fca6835fbeeb09587`
  - `https://github.com/getzola/zola/releases/download/v0.23.6/zola-v0.23.6-x86_64-pc-windows-msvc.zip`
- `glslang-16.7.0-windows-x86_64-release.zip` (`16.7.0`, `12,715,291` B): `33ac52645145fe2f31f4d7bd451d9b5b8843a38d43efb8945aab49cc9fe28ae1`
  - `https://github.com/KhronosGroup/glslang/releases/download/16.7.0/glslang-16.7.0-windows-x86_64-release.zip`

Note: the official `glslang-16.7.0-windows-x86_64-release.zip` archive ships `bin/glslang.exe` (no separate `glslangValidator.exe`).

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `oxipng.exe` | `v10.2.1` | MIT | `991,744` B | `35ae3980ab831af64f4aecc98f69b81bfa146fa750a61d17ebbb12520128cbc8` | 5 sections, 11 reloc blocks / 488 entries, 178 B TLS (0 callbacks), 829 SEH, 196,204 insns, 94 imports (`hle=16 host=77 stub=1 unres=0`, Linux `94/94`) |
| `zola.exe` | `v0.23.6` | MIT | `52,891,136` B | `b3ae28dda07057979e13978ea6eb1d9bb3c77050d037c29f65c481cc60cdc9ba` | 6 sections, 2,896 reloc blocks / 85,744 entries, 888 B TLS (1 callback), 67,913 SEH, 6,704,020 insns, 273 imports (`hle=37 host=233 stub=3 unres=0`, Linux `273/273`) |
| `glslang.exe` | `16.7.0` | BSD-3 / Apache-2.0 | `5,184,512` B | `df70126aa068f81fcd6e09103465e558d440756d9aeddf7195c57ad077685d66` | 6 sections, 83 reloc blocks / 12,056 entries, 417 B TLS (2 callbacks), 8,332 SEH, 911,688 insns, 242 imports (`hle=10 host=232 stub=0 unres=0`, Linux `242/242`) |

## HLE Changes (`crates/al-hle/src/win64_os_ext/`)

Strictly scoped edits inside `crates/al-hle/src/win64_os_ext/` (zero external crates, zero changes to `Cargo.toml`/`Cargo.lock`):

1. `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs`
   - Added 5 missing `msvcp140.dll` exports discovered by `glslang.exe`:
     - `?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ`: reads `_IGnext` (`+0x38`) and `_IGcount` (`+0x50`), decrements count, advances next pointer, and returns the previous pointer with null guards.
     - `?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAADD@Z`: swaps `basic_ios<char>::_Fillch` at `+0x58` and returns the prior fill byte.
     - `?flags@ios_base@std@@QEAAHH@Z`: updates `ios_base::_Fmtfl` at `+0x18` masked to `_Fmtmask` (`0xFFFF`) and returns the prior flags.
     - `?precision@ios_base@std@@QEAA_J_J@Z`: updates `ios_base::_Prec` at `+0x20` and returns the prior precision.
     - `?precision@ios_base@std@@QEBA_JXZ`: reads `ios_base::_Prec` at `+0x20`.
   - Wired `?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z` from a `null` stub to `msvc_openmode_to_c_mode` plus `crt_gdi_ext::hle_crt_fopen_s`, sharing the runtime `FILE*` table, VFS router, `errno`, and working directory.
   - Updated `hle_streambuf_xsputn`, `hle_streambuf_sputn`, and `hle_streambuf_sputc` (with helper `streambuf_call_overflow`) so non-std `basic_streambuf<char>` instances (including `std::basic_filebuf<char>`) copy into `_Pnext`/`_Pcount` (`+0x40`/`+0x58`) and dispatch guest vtable slot 3 (`overflow`) / slot 9 (`xsputn`) instead of discarding output bytes.
   - Added `entry695_msvcp140_streambuf_and_ios_exports_behave_safely` unit tests covering `_Gninc`, `fill`, `flags`, `precision` (get/set), `_Fiopen` openmode mapping and null/invalid guards, and buffered `sputc`/`xsputn` with `overflow` callback verification.
2. `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs`
   - Updated `hle_ostream_write` so writes to non-std `std::basic_ostream` instances (such as `std::ofstream`) resolve `basic_ios` via `vbtable[1]`, load `_Mystrbuf` at `+0x48`, and forward `(buf, count)` to `msvcp140_ext::hle_streambuf_sputn`.

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with rebuilt `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry695-m12-prebuilt-oxipng-zola-glslang-and-hle-exports` (branched from `df55f2f`).

### `oxipng/oxipng` `v10.2.1` (Rust MSVC, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `oxipng.exe --version` | `0` (`ExitProcess`) | `710` / `0` | `0` | `129.44ms` | Printed `oxipng 10.2.1` |
| `oxipng.exe -o 4 --out optimized_128.png input_128.png` | `0` (`crt_exit`) | `13,000` / `0` | `0` | `249.07ms` | `65,737 B -> 733 B` (`98.88%` saved); Python decode verified pixel-identical RGBA (`65,536` B) |

### `getzola/zola` `v0.23.6` (Rust MSVC, MIT)

Note: the initial draft `config.toml` used the deprecated `highlight_code` key, which Zola `v0.23.6` rejected cleanly with its exact TOML diagnostic (`exit_code=1`). Replacing it with `smart_punctuation = false` allowed the full build to succeed.

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `zola.exe --version` | `0` (`ExitProcess`) | `477` / `0` | `0` | `677.73ms` | Printed `zola 0.23.6` |
| `zola.exe --root zola_site build --output-dir zola_public --force` | `0` (`crt_exit`) | `36,531` / `0` | `0` | `961.72ms` | Built site in `335ms`; verified `index.html`, `post/index.html`, `style.css`, and `sitemap.xml` |

### `KhronosGroup/glslang` `16.7.0` (C++ MSVC, BSD-3 / Apache-2.0)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `glslang.exe --version` | `0` (`crt_exit`) | `2,032` / `0` | `0` | `222.21ms` | Printed `Glslang Version: 11:16.7.0`, `SPIR-V Version 0x00010600`, `Khronos Tool ID 8` |
| `glslang.exe -V -o tri.vert.spv tri.vert` | `0` (`crt_exit`) | `117,169` / `0` | `0` | `571.81ms` | `1,220 B` (`305` words), magic `0x07230203`, ver `1.0`, `71` insns, `1` entry point, `1` func |
| `glslang.exe -V -o tri.frag.spv tri.frag` | `0` (`crt_exit`) | `116,707` / `0` | `0` | `484.42ms` | `760 B` (`190` words), magic `0x07230203`, ver `1.0`, `45` insns, `1` entry point, `1` exec mode, `1` func |
| `glslang.exe -D -V -e main -S comp -o scale.comp.spv scale.hlsl` | `0` (`crt_exit`) | `44,025` / `0` | `0` | `337.24ms` | `1,248 B` (`312` words), magic `0x07230203`, ver `1.0`, `77` insns, `1` entry point, `1` exec mode, `1` func |

## Fixture & Output SHA-256 Hashes

- `fixtures/input_128.png` (`65,737` B): `acdff3fa6cc1534da05e26942258114611be1663ae1adf44c2074bd979c6215a`
- `out/oxipng/optimized_128.png` (`733` B): `933a0be7e54cab44d19a97e6396a732762867ffa3619017cd65c35fa1170440c`
- Decoded RGBA bytes (`65,536` B, identical for input and output): `d386c7500dca1380acfe6300ba6860e6287257cffd1fc3a29e3bc5e341fc6ca2`
- `out/zola_public/index.html` (`430` B): `9feb0bf7820a82c31224dc041e1207bfa91887cd2f75322f8dfde5c35905a94e`
- `out/zola_public/post/index.html` (`524` B): `2272481d8822cb2cecd1e9748d7fce1edbb5655a0df4d40cd062ed77d1e2b440`
- `out/zola_public/style.css` (`82` B): `d1480a012df0e1f436495fa2737a939cb61478cd67ed552b72be00e2dd4f71e6`
- `out/zola_public/sitemap.xml` (`285` B): `1896e5e9b09a560de27177800523c0f9e93736dd150ae7fab8590a6d96c8e908`
- `fixtures/shaders/tri.vert` (`272` B): `e14757f40f3b2b67daed2a809c9eb9e2851eaf5e6cc6ad44a35522295ca382b5`
- `fixtures/shaders/tri.frag` (`201` B): `f753f5e7fd1a554c2eae53d4c7ab068c1b264a78ced8821db5cd533133e702d1`
- `fixtures/shaders/scale.hlsl` (`331` B): `a705935aef0a2df27d3551b9a2cd72f0911309c5d9432495f569842ebf073873`
- `out/glslang/tri.vert.spv` (`1,220` B): `92482784e2c3ed96395b378c2c9de10b02e041e7daa30abf2ccac92f559aee7a`
- `out/glslang/tri.frag.spv` (`760` B): `2e7fd0ea605f5fecf245a8788b80195042556aaba7151f3514b6fff69d398134`
- `out/glslang/scale.comp.spv` (`1,248` B): `c8e7f042ab8d6765bf52b8cddc5c1bded5ae8b323106f234bf91c5cb6b0309c6`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `1m 12s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `47.34s`).
  - `cargo test -p al-hle --lib -q`: passed (`1140 passed; 0 failed; 1 ignored; 12.32s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -- --nocapture`: passed (`1 passed; 0 failed; 0 ignored; 0.23s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`5m 46s`).
  - `verify_outputs.py oxipng zola glslang`: passed all checks (`OXIPNG PASS`, `ZOLA PASS`, and 3/3 `SPIR-V PASS`).
  - `cargo run -p xtask -- policy`: `PASS (1318 files scanned under /mnt/d/AnotherLayer-wt-695)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-695)`.
