# Entry #779: M12 HarfBuzz, libavif, xxHash, yq, and expat Batch 16

**Date:** 2026-12-24
**Branch:** `entry779-m12-libjpeg-brotli-xxhash-glslc-batch16`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified official, unmodified Windows x64 open-source releases (stored strictly in `/tmp/al_test_779/` outside the repository) across diverse human-written native toolchains (multi-DLL C/C++ MinGW stack, C/C++ MSVC AV1 codec, C MinGW GCC 16.1.1 AVX2 hasher, Go runtime, and C MSVC XML parser) under `al-run --exec <exe> --no-gpu` on Linux (WSL).

This batch surfaced 3 genuine missing Win64 OS exports inside the `harfbuzz/harfbuzz` `15.2.0` suite:
- `msvcrt.dll!_snwprintf_s` (and `ucrtbase.dll` alias), required to load `libglib-2.0-0.dll` (blocking `hb-shape.exe`, `hb-info.exe`, `hb-subset.exe`, `hb-raster.exe`, `hb-view.exe`, and `hb-vector.exe`).
- `msvcrt.dll!swprintf_s` (and `ucrtbase.dll` alias), also required by `libglib-2.0-0.dll`.
- `gdi32.dll!GetRegionData`, required by `libcairo-2.dll` (blocking `hb-view.exe`).

Implementing those 3 exports in `crates/al-hle/src/win64_os_ext/human_cpp_batch16.rs` (zero duplicate symbols, reusing `cli_batch8_ext::hle_crt_stdio_common_vswprintf` and `godot_msvcrt_gdi_final.region_rects`) unblocked all 6 HarfBuzz command-line tools end-to-end on the very first run after rebuilding `al-run`.

Note on tool selection: Entry #776 already live-verified `google/brotli` `v1.2.1`, and `google/shaderc` (`glslc.exe`) and `capnproto/capnproto` do not publish standalone Windows x64 GitHub release zips. `libjpeg-turbo/libjpeg-turbo` `3.2.2` publishes an NSIS installer (`libjpeg-turbo-3.2.2-vc-x64.exe`, no `7z` installed on this machine), and `assimp/assimp` `v6.0.6` ships `assimp-vc145-mt.dll` (without `assimp.exe`; `279/279` imports already resolved in our audit). We therefore paired `Cyan4973/xxHash` `v0.8.4` and `mikefarah/yq` `v4.55.1` with `AOMediaCodec/libavif` `v1.4.2`, the full `harfbuzz/harfbuzz` `15.2.0` multi-DLL suite, and `libexpat/libexpat` `R_2_11_0` (`xmlwf.exe`).

### Live-Verified End-to-End (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `live_com_leaked=0`)

1. **`harfbuzz/harfbuzz` `15.2.0` (MIT, multi-DLL C/C++ MinGW stack: 6 EXEs loading `libharfbuzz-0.dll`, `libglib-2.0-0.dll`, `libintl-8.dll`, `libgobject-2.0-0.dll`, `libffi-8.dll`, `libharfbuzz-subset-0.dll`, `libharfbuzz-raster-0.dll`, `libharfbuzz-cairo-0.dll`, `libcairo-2.dll`, `libpixman-1-0.dll`, `libpng16-16.dll`, `libz-1.dll`):**
   - Static OS import coverage after batch 16: `libglib-2.0-0.dll` `273/273` OS imports (previously missing `_snwprintf_s` and `swprintf_s`), `libcairo-2.dll` `167/167` OS imports (previously missing `GDI32.dll!GetRegionData`), `libpixman-1-0.dll` `43/43`, `libffi-8.dll` `28/28`, `libintl-8.dll` `24/24`, `libz-1.dll` `44/44`. (Static `--inspect-only` reports companion DLL imports as unresolved until the dynamic loader loads them from the EXE directory at runtime, shown as `dyn_load=3..8` below.)
   - `hb-shape.exe --version`: printed `hb-shape.exe (HarfBuzz) 15.2.0` (`dyn_load=3`, `hle_calls=210`, `wall=182.97ms`).
   - `hb-shape.exe DejaVuSans.ttf "AnotherLayer"`: emitted `[A=0+1401|n=1+1298|o=2+1253|t=3+803|h=4+1298|e=5+1260|r=6+842|L=7+1141|a=8+1255|y=9+1212|e=10+1260|r=11+842]` (`dyn_load=3`, `hle_calls=494`, `wall=223.92ms`).
   - `hb-info.exe --version`: printed `hb-info.exe (HarfBuzz) 15.2.0` (`dyn_load=5`, `hle_calls=1,158`, `wall=269.32ms`).
   - `hb-subset.exe --version`: printed `hb-subset.exe (HarfBuzz) 15.2.0` (`dyn_load=4`, `hle_calls=216`, `wall=225.35ms`).
   - `hb-subset.exe DejaVuSans.ttf --text="AnotherLayer" --output-file=subset.ttf`: shrunk `759,720`-byte font to `5,928`-byte valid TrueType subset (`dyn_load=4`, `hle_calls=1,370`, `wall=207.40ms`).
   - `hb-info.exe subset.ttf`: confirmed `Family: DejaVu Sans`, `Unicode count: 10`, `Glyph count: 11` (10 unique characters plus `.notdef`), `Units-Per-EM: 2048` (`dyn_load=5`, `hle_calls=1,342`, `wall=178.77ms`).
   - `hb-shape.exe subset.ttf "AnotherLayer"`: emitted identical glyph advance widths (`[gid1=0+1401|gid6=1+1298|gid7=2+1253|gid9=3+803|gid5=4+1298|gid4=5+1260|gid8=6+842|gid2=7+1141|gid3=8+1255|gid10=9+1212|gid4=10+1260|gid8=11+842]`, `wall=220.05ms`).
   - `hb-raster.exe --version` (`dyn_load=6`, `wall=179.79ms`) and `hb-raster.exe DejaVuSans.ttf "Hi" --output-file=hi.png --font-size=64`: wrote valid `98x108` PNG (`579` B, `hle_calls=663`, `wall=194.68ms`).
   - `hb-view.exe --version` (`dyn_load=8`, `wall=262.08ms`) and `hb-view.exe DejaVuSans.ttf "Hi" --output-file=view.png --font-size=64` (via `libcairo-2.dll` using `GetRegionData`): wrote valid `98x107` PNG (`329` B, `hle_calls=871`, `wall=270.31ms`).
   - `hb-vector.exe --version`: printed `hb-vector.exe (HarfBuzz) 15.2.0` (`dyn_load=5`, `hle_calls=229`, `wall=221.13ms`).

2. **`AOMediaCodec/libavif` `v1.4.2` (BSD-2-Clause, C/C++ MSVC with `aom 3.14.1`, `dav1d 1.5.3`, and `libyuv 1924`):**
   - Import coverage: `avifenc.exe` `129/129` (`hle=11`, `host=118`, `stub=0`, `unresolved=0`); `avifdec.exe` `124/124` (`hle=11`, `host=113`, `stub=0`, `unresolved=0`).
   - `avifenc.exe --version`: printed `Version: 1.4.2 (dav1d [dec]:1.5.3-0-gb546257, aom [enc]:3.14.1)` and `libyuv : available (1924)` (`hle_calls=8`, `wall=460.33ms`).
   - `avifenc.exe -q 80 -s 8 in.y4m out.avif`: encoded `128x128` I420 Y4M (`24,625` B) into `1,374`-byte AV1 `.avif` (`hle_calls=2,356`, `wall=2915.45ms`).
   - `avifdec.exe --info out.avif`: parsed AV1 container cleanly (`hle_calls=495`, `wall=349.99ms`).
   - `avifdec.exe out.avif dec.y4m`: decoded back to `24,660`-byte Y4M (`hle_calls=492`, `wall=502.06ms`). Roundtrip pixel quality: `MSE=0.4014`, `PSNR=52.09 dB`.

3. **`Cyan4973/xxHash` `v0.8.4` (BSD-2-Clause, C MinGW GCC 16.1.1 AVX2 autoVec: `xxhsum.exe`):**
   - Import coverage: `74/74` (`hle=13`, `host=61`, `stub=0`, `unresolved=0`).
   - `--version`: printed `xxhsum.exe 0.8.4 by Yann Collet` (`AVX2 detected`, `GCC 16.1.1`, `hle_calls=189`, `wall=671.41ms`).
   - `1,048,576`-byte (1 MiB) deterministic payload:
     - `-H0 payload.bin` (XXH32): `31754243  payload.bin` (`hle_calls=54`, `wall=178.93ms`).
     - `-H1 payload.bin` (XXH64): `a44d6761cf467d7d  payload.bin` (`hle_calls=66`, `wall=111.00ms`).
     - `-H2 payload.bin` (XXH3_128): `8e85520ed71a8dcbf5dc59add6cbaf4d  payload.bin` (`hle_calls=90`, `wall=118.07ms`).
     - `-H3 payload.bin` (XXH3_64): `XXH3_f5dc59add6cbaf4d  payload.bin` (`hle_calls=69`, `wall=148.75ms`).
   - `-c payload.xxh64`: printed `payload.bin: OK` (`hle_calls=43`, `wall=5342.46ms`).

4. **`mikefarah/yq` `v4.55.1` (MIT, Go Windows x64: `yq_windows_amd64.exe`):**
   - Import coverage: `48/48` (`hle=10`, `host=38`, `stub=0`, `unresolved=0`).
   - `--version`: printed `yq (https://github.com/mikefarah/yq/) version v4.55.1` (`hle_calls=731`, `dyn_load=9`, `dyn_proc=23`, `wall=626.11ms`).
   - `-o=json ".features[].name" sample.yaml`: emitted `"avif"`, `"harfbuzz"`, `"xxhash"` (`hle_calls=554`, `dyn_load=9`, `dyn_proc=26`, `wall=343.14ms`).

5. **Bonus: `libexpat/libexpat` `R_2_11_0` (MIT, C MSVC: `xmlwf.exe`):**
   - Import coverage: `103/103` (`hle=14`, `host=88`, `stub=1`, `unresolved=0`).
   - `-v`: printed `xmlwf.exe using expat_2.11.0` (`hle_calls=62`, `wall=215.75ms`).
   - `valid.xml`: passed cleanly (`exit_code=0`, `hle_calls=132`).
   - `bad.xml`: reported `bad.xml:1:18: mismatched tag` (`exit_code=2`, expected).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch16.rs` (new):**
   - Implemented `msvcrt.dll` / `ucrtbase.dll` `_snwprintf_s` (supporting `_TRUNCATE == usize::MAX`, explicit `count == 0`, explicit `count < size_of_buffer`, and buffer-clear on overflow) and `swprintf_s` (strict overflow clear + `-1`), reusing `cli_batch8_ext::hle_crt_stdio_common_vswprintf` with 8 contiguous Win64 `va_list` argument slots.
   - Implemented `gdi32.dll!GetRegionData` querying or serializing `RGNDATAHEADER` (32 bytes, `RDH_RECTANGLES`, bounding box) and `RECT` entries (16 bytes each) directly from `godot_msvcrt_gdi_final.region_rects`.
   - Added 5 unit tests covering export classification/lookup, `_snwprintf_s` truncation contracts, invalid pointer rejection, `swprintf_s` overflow clearing, and `GetRegionData` size query, buffer-too-small, single-rect, and empty-region serialization.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `pub mod human_cpp_batch16;` and wired `classify_export`/`lookup_export` (3 lines added).

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloaded archives, extracted binaries, and test outputs stayed strictly in `/tmp/al_test_779/` (never committed).

| File | SHA-256 | Source / License |
| :--- | :--- | :--- |
| `harfbuzz-win64.zip` | `43c087782785cb87eb487e4347daa48952983551ab66a497fef680717c43f671` | `harfbuzz/harfbuzz` `15.2.0` (MIT) |
| `libavif-win.zip` | `cb2d9fea43dcbab1d0707e3b37eb7b08070ad2fb60a2c188c39ec12382c0484a` | `AOMediaCodec/libavif` `v1.4.2` (BSD-2-Clause) |
| `xxhsum_win64_v0_8_4.zip` | `58e3dcb7063eb3829418453702556cdb2b52e7c9082215fcd4e9135fabbd4ed9` | `Cyan4973/xxHash` `v0.8.4` (BSD-2-Clause) |
| `yq_windows_amd64.zip` | `2f83d888e1d1338d45e962b48e9e96c89d38a697d13e9f9c433868f1972e77cd` | `mikefarah/yq` `v4.55.1` (MIT) |
| `expat-win64.zip` | `7c956286285345a740fa4d3e0bd1889d40938732617dc9f34218c13f85ccd077` | `libexpat/libexpat` `R_2_11_0` (MIT) |
| `assimp-windows-x64-v6.0.6.zip` | `e610390f681f1afd3a8de88dd32162aa8e9be5a468176517db73ab0c42f75bcc` | `assimp/assimp` `v6.0.6` (BSD-3-Clause, DLL audit only) |
| `libjpeg-turbo-3.2.2-vc-x64.exe` | `840e57bcadd672694fdd7e5c1dee92b46a388a5c07d86cdd7189353ed1f4d702` | `libjpeg-turbo/libjpeg-turbo` `3.2.2` (BSD-3/IJG, NSIS installer) |

### Key Binaries and Verified Outputs

- `hb-shape.exe`: `c24bf7c814432b5cfa0322a0dee56f923c9f056e14143333acfdcec8d7731f19`
- `hb-info.exe`: `167dcf275b1c6fb5e21b3f810fb699a065ac94f67c5dcfd31f1d3e446854391d`
- `hb-subset.exe`: `43a1cc3192ae25bf62439f83942cb9a1a2502a499436fe476a548aa8dce1b99f`
- `hb-view.exe`: `9950925ad3995d8cdd060117b13366cf7858ec85937b0ecedc20ebb3563a0d6f`
- `hb-raster.exe`: `4ee1e2213a5649253d26b5d4569723e96c3d6e78f6e9817516eae43db5b80688`
- `libharfbuzz-0.dll`: `af026e193b58fefc3d84876e08a03a363829062e5a74310d7f3675af4458b966`
- `libglib-2.0-0.dll`: `8f79f1ae992e5a1fc792cf1e5abbbd85ac2e95c57e49896284b09ac35bf428d9`
- `libcairo-2.dll`: `fb4b89bc2f20e84a419fe5d421076301a8365aeadf226ebe133406e613a72af1`
- `avifenc.exe`: `42312321ed9f715987cb3623292eaedc778970b45efb9b1de62ce795f61991a0`
- `avifdec.exe`: `a03664ddffb9d847eb484af6ceeffce96e03d641da5c577d26662487dee689f2`
- `xxhsum.exe`: `2b61362a094f4d889d18ee9978605dec10b188e55b56e86ad4ed0b3074f6f797`
- `yq_windows_amd64.exe`: `a9d709afb70d6ac5dc1a4e710560158c856b62041ca2759aa7fdb2b1f8929878`
- `xmlwf.exe`: `3302a712c9f649c509d5427a9048020c218385147459183a58ac5f951dff5eb5`
- `subset.ttf` (`5,928` B): `2359d309381c39c43da66082c314da78faa0428c01cc7a6d15312618e10cc313`
- `hi.png` (`579` B, `98x108`): `56c92d49aee5643db63d69b9203495909e12a4268cb4824112703ff6a182e904`
- `view.png` (`329` B, `98x107`): `7e2d5cf2ce92245b0e17353ba3778c5eae2cb85090e42196254e661d972377fe`
- `in.y4m` (`24,625` B): `de288afb521456e4aa76368f8ea3c7810ead2de4d899fe88e15c5de3f69ed7ed`
- `out.avif` (`1,374` B): `382266993831e84255e7bb0c1aa20bbdc28f5e355be6b4f3fd5b000f58644a21`
- `dec.y4m` (`24,660` B): `9cc28f943b6c72ab90acc1470b5d8bffde62b4e708e36c44fe4126b5f8fd28ac`
- `payload.bin` (`1,048,576` B): `d0e764d63df5b2f5f808f3e67ea376b32e2a29b3d43ab9ba0ca9534120a91b9d`
- `payload.xxh64` (`30` B): `42e469dad0e79d801599d3b683a8fd79142fd0845d5ab9426327217e1cf3f92e`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings, `1m 35s`; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch16`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch16`: passed (`5 passed; 0 failed; 0 ignored; 0.05s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.10s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`12m 01s`, rebuilt prior to live HarfBuzz 15.2.0 verification).
- `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-779`: passed (`1536` files scanned).
- `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-779`: passed (`48` progress/trace files validated).
