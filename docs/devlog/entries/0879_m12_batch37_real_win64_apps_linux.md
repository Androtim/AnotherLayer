# Entry #879: M12 Batch 37 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry879-m12-batch37-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **10 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch37.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs` with three minimal `pub(super)` visibility widenings in `cli_batch8_ext.rs` and `godot_batch4.rs`), unlocking live Linux execution across **4 major C++, ONNX Runtime, and Dart VM binaries**:

- `shaka-project/shaka-packager` `v3.9.3` (`BSD-3-Clause`, Google C++ DASH/HLS media packager): **`_mbschr`, `_mbsnbcpy_s`, `CertFreeCRLContext`, `CertFreeCTLContext`, and `wldap32.dll!#45` (`ldap_bind_sA`) unlocked both tools** (`packager-win-x64.exe` and `mpd_generator-win-x64.exe`), printing `v3.9.3-0a8ba4f-release` with `exit_code=0` (`crt_exit`, `hle_errors=0`) plus full `--help` output (`25,633` and `5,447` HLE calls).
- `rhasspy/piper` `2023.11.14-2` (`MIT`, C++ ONNX Runtime neural TTS suite): **a single export (`MSVCP140.dll!??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAF@Z`) eliminated the cascade blocking `onnxruntime.dll` (`361/362` -> `362/362`), `piper_phonemize.dll`, `espeak-ng.dll`, and `piper.exe`**, letting `piper.exe` exit `0` on both `--version` (`1.2.0`, `7,201` HLE calls) and `--help` (`7,278` HLE calls, `hle_errors=0`).
- `sass/dart-sass` `2.3.0` (`MIT`, Google Dart SDK 3.14.4 VM `dart.exe`): **`PathAllocCanonicalize`, `EnumerateLoadedModulesEx`, `InetPtonW`, and `InetNtopW` unlocked `dart.exe` to `241/241` imports (`unresolved=0`)**, printing `Dart SDK version: 3.14.4 (stable)` and full `--help` (`exit_code=0`, `hle_calls=386`, `hle_errors=0`).

It live-verifies **16 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / ISC)** official, unmodified Windows x64 open-source releases (**21 distinct `.exe` binaries**, zero overlap with Batches 1-36, unpacked strictly inside `/tmp/m12_batch37/` in WSL and removed completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C, C++, C++/ONNX, Google Dart VM, Haskell/GHC, Go, Rust MSVC, and Rust MinGW-GNU. Every verified run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `shaka-project/shaka-packager` `v3.9.3` (`BSD-3-Clause`, C++ media packager, 2 tools): **unlocked both** `packager-win-x64.exe` and `mpd_generator-win-x64.exe` (`exit_code=0` on `--version`, full `--help` output)
2. `rhasspy/piper` `2023.11.14-2` (`MIT`, C++ ONNX Runtime neural TTS + `piper_phonemize.dll` + `espeak-ng.dll`): **unlocked** (`exit_code=0` on `--version` and `--help`, `7,278` HLE calls)
3. `sass/dart-sass` `2.3.0` (`MIT`, Google Dart SDK 3.14.4 VM `dart.exe`): **unlocked `237/241` -> `241/241`** (`exit_code=0` on `--version` and `--help`, `386` HLE calls)
4. `dbry/WavPack` `5.9.0` (`BSD-3-Clause`, C lossless audio suite, 4 tools: `wavpack.exe`, `wvunpack.exe`, `wvgain.exe`, `wvtag.exe`): **bit-exact lossless encode + decode roundtrip** (`tone.wv` `12,724` B, `tone_dec.wav` `32,044` B, `bit_exact=True`), plus `wvgain.exe -a` ReplayGain analysis (`exit_code=0`)
5. `jmacd/xdelta` `v3.3.0` (`Apache-2.0`, C binary delta tool `xdelta3.exe` + `xdelta3decode.exe`): **byte-exact binary diff + patch roundtrip** (`delta.xdelta` `259` B, `recovered.bin` `3,800` B, `exact=True`, `exit_code=0`)
6. `vgmstream/vgmstream` `r2168` (`ISC`, C audio stream decoder `vgmstream-cli.exe`): JSON metadata extraction (`-m -I`) and WAV decoding (`32,044` B, **bit-identical SHA-256 match** with `wvunpack.exe` output, `exit_code=0`)
7. `zachjs/sv2v` `v0.0.13` (`BSD-3-Clause`, Haskell/GHC SystemVerilog-to-Verilog compiler): compiled `counter.sv` to valid Verilog `counter.v` (`223` B, `exit_code=0`, `2,668` HLE calls)
8. `dhall-lang/dhall-haskell` `1.42.2` (`BSD-3-Clause`, Haskell/GHC typed config language): evaluated and normalized `cfg.dhall` to `{ msg = "Hello, AnotherLayer!", sum = 42 }` (`exit_code=0`, `446/446` imports, `304` HLE calls)
9. `purescript/purescript` `v0.15.17` (`BSD-3-Clause`, Haskell/GHC PureScript compiler, `93.0 MB`, `599,286` relocs): `--version` (`0.15.17`) and `compile --help` (`exit_code=0`, `423/423` imports, `1,947` HLE calls)
10. `VictoriaMetrics/VictoriaMetrics` `v1.159.0` (`Apache-2.0`, Go time-series database): `--version` and `--help` (`exit_code=0`, `50/50` imports, `1,157` HLE calls)
11. `gopasspw/gopass` `v1.18.3` (`MIT`, Go password manager): `--version` and `--help` (`exit_code=0`, `50/50` imports, `1,204` HLE calls)
12. `kubecolor/kubecolor` `v0.9.0` (`MIT`, Go kubectl colorizer): `--kubecolor-version` (`0.9.0`, `exit_code=0`, `48/48` imports, `1,321` HLE calls)
13. `prefix-dev/rattler-build` `v0.82.0` (`BSD-3-Clause`, Rust conda package builder): `--version` and `--help` (`exit_code=0`, `337/337` imports, `106,392` SEH entries, `1,373` HLE calls)
14. `zizmorcore/zizmor` `v1.34.0` (`MIT`, Rust GitHub Actions static security analyzer): real offline JSON audit of `ci.yml` detecting `artipacked` and related issues (`59,235` HLE calls, `hle_errors=0`, `exit_code=14` as documented for findings)
15. `static-web-server/static-web-server` `v2.44.4` (`Apache-2.0`, Rust static HTTP server): `--version` and `--help` (`exit_code=0`, `155/155` imports, `10,238` HLE calls)
16. `lsd-rs/lsd` `v1.2.0` (`Apache-2.0`, Rust MinGW-GNU directory lister): real listing of `lsd_sample` (`alpha.rs`, `beta.cpp`, `exit_code=0`, `260/260` imports, `8,932` HLE calls)

Skipped and follow-up probes (`miniserve`, `colmap/colmap`, `ldc-developers/ldc`, `HaxeFoundation/haxe`, `dart.exe sass.snapshot`, and `zizmor.exe --version`) are recorded below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch37.rs`)

Implemented **10 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`. Reused existing repo helpers via minimal `pub(super)` visibility widenings on `cli_batch8_ext::{alloc_local_zeroed, free_local_mem}` and `godot_batch4::set_wsa_error`:

- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-multibyte-l1-1-0.dll`) (2 exports):**
  - `_mbschr`: scans bounded MBCS strings for single-byte (including terminating NUL) or packed two-byte lead+trail values.
  - `_mbsnbcpy_s`: bounds-checked multibyte byte copy supporting `EINVAL`, `ERANGE`, and `_TRUNCATE` (`STRUNCATE`) with guaranteed NUL termination.
- **`crypt32.dll` (2 exports):**
  - `CertFreeCRLContext`, `CertFreeCTLContext`: safe context release matching `CertFreeCertificateContext`.
- **`wldap32.dll` (1 ordinal alias verified against Wine `wldap32.spec`):**
  - `#45` (`ldap_bind_sA`): forwarded directly to `cli_batch9_ext::hle_ldap_bind_s`.
- **`api-ms-win-core-path-l1-1-0.dll` / `kernel32.dll` / `kernelbase.dll` (1 export):**
  - `PathAllocCanonicalize`: normalizes slashes and collapses `.` / `..` segments while preserving drive, UNC, and extended-length prefixes; enforces `MAX_PATH` (260) unless `PATHCCH_ALLOW_LONG_PATHS` or `PATHCCH_FORCE_ENABLE_LONG_NAME_PROCESS` is set; allocates the NUL-terminated UTF-16 result via `cli_batch8_ext::alloc_local_zeroed` so guest `LocalFree` frees it cleanly.
- **`dbghelp.dll` (1 export):**
  - `EnumerateLoadedModulesEx`: validates the callback pointer (`ERROR_INVALID_PARAMETER` when null) and returns `TRUE` with zero host module disclosure.
- **`ws2_32.dll` / `wsock32.dll` (2 exports):**
  - `InetPtonW`, `InetNtopW`: UTF-16 wrappers delegating directly to `godot_batch4::hle_ws2_inet_pton` and `godot_batch4::hle_ws2_inet_ntop`.
- **`msvcp140.dll` (1 export):**
  - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAF@Z` (`basic_istream<char>::operator>>(short&)`): delegates to `msvcp140_ext::istream_extract_uint_state`, clamps to `i16::MIN..=i16::MAX`, and sets `ios_base::failbit` (`0x02`) on `i16` overflow.

## Live-Verified Batch 37 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `shaka-project/shaka-packager` `v3.9.3` (BSD-3-Clause, Google C++ DASH/HLS media packager)
- **Unlocked by Batch 37:** `_mbschr`, `_mbsnbcpy_s`, `CertFreeCRLContext`, `CertFreeCTLContext`, and `wldap32.dll!#45` resolved all 5 missing OS imports across both binaries.
- `packager-win-x64.exe --version`: printed `packager version v3.9.3-0a8ba4f-release` (`exit_code=0`, `crt_exit`, `11,212` relocs, `15,589` SEH entries, `hle_calls=2,441`, `wall=140.42ms`). `--help` printed full CLI options (`hle_calls=25,633`, `exit_code=1` as upstream documents).
- `mpd_generator-win-x64.exe --version`: printed `mpd_generator version v3.9.3-0a8ba4f-release` (`exit_code=0`, `crt_exit`, `6,448` relocs, `9,200` SEH entries, `hle_calls=876`, `wall=86.63ms`). `--help` printed full usage (`hle_calls=5,447`, `exit_code=1` as upstream documents).

### 2. `rhasspy/piper` `2023.11.14-2` (MIT, C++ ONNX Runtime neural TTS)
- **Unlocked by Batch 37:** adding `MSVCP140.dll!??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAF@Z` cleared the single missing import in `onnxruntime.dll` (`361/362` -> `362/362`), unblocking `piper_phonemize.dll`, `espeak-ng.dll` (`89/89`), and `piper.exe`.
- `piper.exe --version`: printed `1.2.0` (`exit_code=0`, `crt_exit`, `hle_calls=7,201`, `wall=221.31ms`).
- `piper.exe --help`: printed full CLI options (`exit_code=0`, `crt_exit`, `hle_calls=7,278`, `wall=210.87ms`).

### 3. `sass/dart-sass` `2.3.0` (MIT, Google Dart SDK 3.14.4 VM)
- **Unlocked by Batch 37:** `PathAllocCanonicalize` (routed through `api-ms-win-core-path-l1-1-0.dll`, `kernel32.dll`, and `kernelbase.dll`), `EnumerateLoadedModulesEx`, `InetPtonW`, and `InetNtopW` moved `dart.exe` from `237/241` to `241/241` (`unresolved=0`).
- `dart.exe --version`: printed `Dart SDK version: 3.14.4 (stable) (Tue Dec 15 00:00:34 2026 -0800) on "windows_x64"` (`exit_code=0`, `13,060` relocs, `8,025` SEH entries, `hle_calls=385`, `wall=153.73ms`).
- `dart.exe --help`: printed full VM usage (`exit_code=0`, `hle_calls=386`, `wall=149.68ms`).

### 4. `dbry/WavPack` `5.9.0` (BSD-3-Clause, C lossless audio suite)
- All 4 tools passed `--version` (`wavpack 5.9.0`, `wvunpack 5.9.0`, `wvgain 5.9.0`, `wvtag 5.9.0`, `exit_code=0`, `unresolved=0`).
- **Bit-exact lossless audio roundtrip:** encoded 1-second 16 kHz mono 440 Hz PCM `tone.wav` with `wavpack.exe -y -q tone.wav -o tone.wv` (`12,724` B, SHA-256 `b47691eafdb50fbc93e8cbe89c62be6156bfa5edd997bb0edabbb8c3c6ec5e0c`, `exit_code=0`, `hle_calls=134`), decoded with `wvunpack.exe -y -q tone.wv -o tone_dec.wav` (`32,044` B, SHA-256 `7c1d53149d24cb54a92e2f22ccbefe62dc27ada4a41b33296ae641bd9f2eb8b7`, `bit_exact=True`, `exit_code=0`, `hle_calls=114`), and analyzed with `wvgain.exe -a -q tone.wv` (`exit_code=0`, `hle_calls=111`).

### 5. `jmacd/xdelta` `v3.3.0` (Apache-2.0, C binary delta tool)
- `xdelta3.exe -V`: exited `0` (`90/90` imports, `hle_calls=10`).
- **Byte-exact binary diff + patch roundtrip:** encoded `old.bin` -> `new.bin` (`3,800` B) into `delta.xdelta` (`259` B, SHA-256 `40f12a0e69244a4cb03a972a61055ceaae82e8a17a03b04e7b324ba34f515bf8`, `exit_code=0`, `hle_calls=156`) and reconstructed `recovered.bin` (`3,800` B, SHA-256 `bc10212cdaa66a31b609e1056c2672ae42348298c7d3a639dd77b322b0c37d90`, `exact=True`, `exit_code=0`, `hle_calls=98`).

### 6. `vgmstream/vgmstream` `r2168` (ISC, C audio stream decoder)
- `vgmstream-cli.exe -m -I tone.wav`: emitted valid JSON metadata (`sampleRate: 16000`, `channels: 1`, `numberOfSamples: 16000`, `encoding: "16-bit Little Endian PCM"`, `exit_code=0`, `hle_calls=335`).
- `vgmstream-cli.exe -o vgm_dec.wav tone.wav`: decoded to `32,044` B WAV (`exit_code=0`, `hle_calls=351`, SHA-256 `7c1d53149d24cb54a92e2f22ccbefe62dc27ada4a41b33296ae641bd9f2eb8b7`, **bit-identical** to `wvunpack.exe` output).

### 7. `zachjs/sv2v` `v0.0.13` (BSD-3-Clause, Haskell/GHC SystemVerilog-to-Verilog compiler)
- `sv2v.exe --version`: printed `sv2v v0.0.13` (`exit_code=0`, `379/379` imports, `285,176` relocs, `hle_calls=2,568`).
- **Functional HDL compilation:** `sv2v.exe -w counter.v counter.sv` emitted clean Verilog-2005 `counter.v` (`223` B, SHA-256 `42e6eb0469221521b76e8a8e5ca82cd93c0a40e2563ee6c9982dc21abdf603ab`, `exit_code=0`, `hle_calls=2,668`, `wall=1,050.00ms`).

### 8. `dhall-lang/dhall-haskell` `1.42.2` (BSD-3-Clause, Haskell/GHC typed config language)
- `dhall.exe version`: printed `1.42.2` (`exit_code=0`, `446/446` imports, `470,182` relocs, `hle_calls=187`).
- **Functional typechecking & evaluation:** `dhall.exe --file cfg.dhall` printed `{ msg = "Hello, AnotherLayer!", sum = 42 }` (`exit_code=0`, `hle_calls=304`, `wall=1,101.27ms`).

### 9. `purescript/purescript` `v0.15.17` (BSD-3-Clause, Haskell/GHC PureScript compiler)
- `purs.exe --version`: printed `0.15.17` (`exit_code=0`, `423/423` imports, `599,286` relocs, `hle_calls=1,860`, `wall=1,351.09ms`).
- `purs.exe compile --help`: printed full compiler CLI options (`exit_code=0`, `hle_calls=1,947`, `wall=1,418.93ms`).

### 10. `VictoriaMetrics/VictoriaMetrics` `v1.159.0` (Apache-2.0, Go time-series database)
- `victoria-metrics-windows-amd64-prod.exe --version` and `--help`: printed `victoria-metrics-20261218-124345-tags-v1.159.0-0-g23dfa56644` and full flags (`exit_code=0`, `50/50` imports, `71,652` relocs, `hle_calls=1,157`, `wall=260.18ms`).

### 11. `gopasspw/gopass` `v1.18.3` (MIT, Go password manager)
- `gopass.exe --version` and `--help`: printed `gopass 1.18.3 (67d2e771) go1.27.5 windows amd64` and full commands (`exit_code=0`, `50/50` imports, `122,980` relocs, `hle_calls=1,204`, `wall=376.59ms`).

### 12. `kubecolor/kubecolor` `v0.9.0` (MIT, Go kubectl colorizer)
- `kubecolor.exe --kubecolor-version`: printed `0.9.0` (`exit_code=0`, `48/48` imports, `33,162` relocs, `hle_calls=1,321`, `wall=95.93ms`).

### 13. `prefix-dev/rattler-build` `v0.82.0` (BSD-3-Clause, Rust conda package builder)
- `rattler-build.exe --version` and `--help`: printed `rattler-build 0.82.0` and full subcommands (`exit_code=0`, `337/337` imports, `106,392` SEH entries, `hle_calls=1,373`, `wall=747.37ms`).

### 14. `zizmorcore/zizmor` `v1.34.0` (MIT, Rust GitHub Actions static security analyzer)
- **Functional offline workflow audit:** `zizmor.exe --offline --format=json ci.yml` completed analysis (`INFO audit: completed ci.yml`), emitting structured JSON findings starting with `artipacked` (`170/170` imports, `59,027` SEH entries, `hle_calls=59,235`, `hle_errors=0`, `wall=714.78ms`, `exit_code=14` as documented when findings exist).

### 15. `static-web-server/static-web-server` `v2.44.4` (Apache-2.0, Rust static HTTP server)
- `static-web-server.exe --version` and `--help`: printed `Version: 2.44.4` and full options (`exit_code=0`, `155/155` imports, `hle_calls=10,238`, `wall=177.01ms`).

### 16. `lsd-rs/lsd` `v1.2.0` (Apache-2.0, Rust MinGW-GNU directory lister)
- `lsd.exe --version`: printed `lsd 1.2.0` (`exit_code=0`, `260/260` imports, `hle_calls=1,175`).
- **Functional directory listing:** `lsd.exe --color=never lsd_sample` listed `alpha.rs` and `beta.cpp` with Nerd Font glyphs (`exit_code=0`, `hle_calls=8,932`, `wall=145.70ms`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`sass/dart-sass` snapshot execution:** `dart.exe --version` and `dart.exe --help` exit `0` at `241/241` imports (`unresolved=0`), while running `dart.exe src/sass.snapshot --version` timed out at `30s` inside the Dart VM snapshot runtime. Needs focused runtime/thread-scheduling investigation.
2. **`svenstaro/miniserve` `v0.35.0`:** Fails PE64 `.pdata` validation (`RUNTIME_FUNCTION[2] has end_rva 0x5999b332 < begin_rva 0xe90d22ef`).
3. **`zizmorcore/zizmor` `v1.34.0` `--version`:** Printed `zizmor 1.34.0` before exiting with signal `-11` (whereas full offline audit mode `--offline --format=json ci.yml` completed cleanly with `59,235` HLE calls and `hle_errors=0`).
4. **`colmap/colmap` `4.2.1` (`BSD-3-Clause`, C++ 3D photogrammetry):** Unpacked cleanly (`colmap.exe` + `OpenImageIO`, `OpenEXR`, `OpenColorIO`, `Qt6`, `ceres`, `glog`); identified 27 missing OS-DLL exports across its dependency graph (mostly `msvcp140.dll` `codecvt` virtual methods plus `_mbsnicmp`, `_stricmp_l`, `_strnicmp_l`, `isleadbyte`, `__initialize_lconv_for_unsigned_char`, and `CryptEnumProvidersA`). Good target for a dedicated Batch 38 `codecvt` pass.
5. **`ldc-developers/ldc` `v1.43.0`:** Official Windows release executable `ldc2-1.43.0-windows-multilib.exe` is a 32-bit installer SFX (`mach=0x14c`), so it was skipped.
6. **`HaxeFoundation/haxe` `4.3.7`:** Skipped prior to download because its license manifest covers mixed licenses including GPLv2+ compiler components.
7. **`wavpack` / `wvunpack` CLI paths:** Treat leading `/` (such as `/tmp/...`) as Windows switch options; passing relative filenames inside the working directory works identically to native Windows.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch37/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `wavpack-5.9.0-x64.zip` | 426,226 | `ad5e94bcde6f4edfc859210d98f144f225805a391c633c68f6dbb15a9e52570e` | BSD-3-Clause |
| `xdelta3-3.3.0-windows-x86_64.zip` | 194,937 | `06e24bbefb3260242e5a183c81c8eef66734d595708a435d1df2087956438851` | Apache-2.0 |
| `vgmstream-win64.zip` | 4,574,355 | `692d45070852a35c1fa42726aa3c9de528e44eec925d37d99b1074256b99a229` | ISC |
| `packager-win-x64.exe` | 5,266,944 | `ef9cdc9f09cd86321f995c4a6b8dcaf96bcc853707caaf304cb9a0e76f6d68f6` | BSD-3-Clause |
| `mpd_generator-win-x64.exe` | 2,787,328 | `9777c3c6bb27f68689a0044ad36cdbbffae1235cefc9c11cbd3c645baf9ba19d` | BSD-3-Clause |
| `piper_windows_amd64.zip` | 22,477,236 | `f3c58906402b...` (see full 64-hex binary hashes below) | MIT |
| `dart-sass-2.3.0-windows-x64.zip` | 4,836,518 | `9cebb985025c8aa9c8403d33573680fda6cd9c19e4de3457dea7d3bff0b6a7f2` | MIT |
| `sv2v-Windows.zip` | 6,008,450 | `5fd5ae5177d88999e333db21cdfa1796e60e557586df10bc0bdd378b94e9eb71` | BSD-3-Clause |
| `dhall-1.42.2-x86_64-windows.zip` | 12,334,490 | `c2447b8406d11611f43c47366fc93baa8061961736b46b9822077625cbd8ff9e` | BSD-3-Clause |
| `win64.tar.gz` | 20,759,849 | `18fb8fd181edc420df7894726631365039e8a742374e6856556b77a51606a259` | BSD-3-Clause |
| `victoria-metrics-windows-amd64-v1.159.0.zip` | 7,654,778 | `5655651ca09124e77ae81b78ab5efa2b10947f023f70b20ce305dfceb84d37d7` | Apache-2.0 |
| `gopass-1.18.3-windows-amd64.zip` | 10,722,691 | `d5fd9e0e5d113155fa301c625f0191211d3054f14e4de50f8c2847c3ee0f67d4` | MIT |
| `kubecolor_0.9.0_windows_amd64.zip` | 3,096,223 | `0a357d019d8cd070617bea75a678baa16063a7c0f646d0a436f11bcdda6fa0e4` | MIT |
| `rattler-build-x86_64-pc-windows-msvc.zip` | 15,127,858 | `963abab86c74faf69d20c1c65cdbfe7fd74f3b7cf927e786e6239c64a771dfb9` | BSD-3-Clause |
| `zizmor-x86_64-pc-windows-msvc.zip` | 9,261,953 | `c80588cb3a9e2babd751f8eb0af2952b1e678b663ad35b0e75a67042514b76ba` | MIT |
| `static-web-server-v2.44.4-x86_64-pc-windows-msvc.zip` | 3,146,145 | `6ff0d3b54a85a95e64604061043c73cd2c0ba11082ea9ebd1c9d1e0879746237` | Apache-2.0 |
| `miniserve-0.35.0-x86_64-pc-windows-msvc.exe` | 2,191,360 | `3229e75b40b3870382d23c9a0ecec880b9bd5f6e49160ce602bb15d00f275b6a` | MIT |
| `lsd-v1.2.0-x86_64-pc-windows-gnu.zip` | 1,895,357 | `f0b83b42d6e9a92a1da6dfc61c46a862574c9cadcb035b0493ae48479bdaa6bb` | Apache-2.0 |
| `colmap-x64-windows-nocuda.zip` | 127,731,595 | `c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae` | BSD-3-Clause |
| `ldc2-1.43.0-windows-multilib.exe` | 81,649,952 | `729c16431c790c2090d2d2cab75a1b614f39feea2e47554556a98ee1326efa5d` | BSD-3-Clause |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/wavpack/wavpack.exe` (`321,536` B): `e26ad2ed3c8e417bd62e0b8eb4ee9b9e2f261a859c9cc18c99026e2b7f8fc661`
- `bin/wavpack/wvunpack.exe` (`185,856` B): `9ed083b1c80392e1035125d1576c39151079ff160fb6bf7635e782186c11aae7`
- `bin/wavpack/wvgain.exe` (`144,896` B): `b0a743cc0ed80f78dcd728876e9561a9acbda0c6912d021b6891b8c639d89b11`
- `bin/wavpack/wvtag.exe` (`123,904` B): `343555e7b59fb218a2f96b4f708283cbf826c3a193021856be6958573c272286`
- `bin/xdelta3/xdelta3-3.3.0-windows-x86_64/xdelta3.exe` (`352,768` B): `164f7bea9c480fca5613f0016f545304210e7e99203fedd965849306ccb862e6`
- `bin/xdelta3/xdelta3-3.3.0-windows-x86_64/xdelta3decode.exe` (`51,712` B): `47881f40fe523d801581b8f03324362c41bef3bbfd78216c62e2de177607c4b2`
- `bin/vgmstream/vgmstream-cli.exe` (`3,135,488` B): `10fb0691538d3133f0115a071f89775fc99f32210b7e5991cfc3c2869247e4b2`
- `bin/shaka_packager/packager-win-x64.exe` (`5,266,944` B): `ef9cdc9f09cd86321f995c4a6b8dcaf96bcc853707caaf304cb9a0e76f6d68f6`
- `bin/shaka_mpd/mpd_generator-win-x64.exe` (`2,787,328` B): `9777c3c6bb27f68689a0044ad36cdbbffae1235cefc9c11cbd3c645baf9ba19d`
- `bin/piper/piper/piper.exe` (`509,952` B): `96f3da3811151580073e40bb4dd20eb0fb8115f5f5f76e2fb54282b3edfa5c1f`
- `bin/piper/piper/onnxruntime.dll` (`9,271,704` B): `a630f67f4a82b6689e4178bf81d362d945522dd907b2a92cb43cebf72c83a06f`
- `bin/piper/piper/piper_phonemize.dll` (`407,040` B): `4b5f344b2f31204a8a94a0bf485f93e4971671e81188a0d67f326e113bfb0b2e`
- `bin/piper/piper/espeak-ng.dll` (`380,928` B): `9588480f8197df62fd8461a8431f8eaec6e8e7749c5ffcbe7fee656fe40a2189`
- `bin/dart_sass/dart-sass/src/dart.exe` (`5,411,840` B): `0a81bcb4d30d512056f32d0b917cc0193cc6ee782d85161d024a83347bad132f`
- `bin/sv2v/sv2v-Windows/sv2v.exe` (`26,856,448` B): `1f3c2b96e212592e6f4a2ecff3209f211277834540d8a9309ecee50a45adc699`
- `bin/dhall/bin/dhall.exe` (`54,851,584` B): `02f8f94bc7d28ee593cf3edbec7a8ffd1572cfe5a627171d7136b1e4c5c9482b`
- `bin/purescript/purescript/purs.exe` (`92,972,032` B): `9ecfd68ef35c477213e5dbde7579b71d14f79225294515b978e9d046d85f006b`
- `bin/victoriametrics/victoria-metrics-windows-amd64-prod.exe` (`19,577,344` B): `419500b59baf520399ccdd84dbdf29598367fd32d1333c9c43a002f9c82b36d8`
- `bin/gopass/gopass.exe` (`27,270,656` B): `ba4368afb5c24bf1257329bbdb8c5dade3f16205c75bd641be7df7e54217e2bc`
- `bin/kubecolor/kubecolor.exe` (`7,283,200` B): `3843b97bba4002aaf30db77759d8e8f1eecb849f33a212c71033fe58c7f54776`
- `bin/rattler_build/rattler-build-x86_64-pc-windows-msvc/rattler-build.exe` (`39,544,600` B): `ecf7c90202111c01f554c5334692913f600c39cb9307826da9f0f9c588efa018`
- `bin/zizmor/zizmor.exe` (`37,585,408` B): `9e442cdc9c2dbac06d9d59f776f241b92b1df8799985bf1b9b491069324c5525`
- `bin/static_web_server/static-web-server-v2.44.4-x86_64-pc-windows-msvc/static-web-server.exe` (`7,105,536` B): `7080f015bb483908a57c87848a52c39faedd96311c9df8302e0a82798c57c955`
- `bin/lsd/lsd-v1.2.0-x86_64-pc-windows-gnu/lsd.exe` (`4,315,136` B): `e0b065770707c3b39c7a47a674eb44e25afa65915d2cfadc7efcd078c53db036`
- `work/tone.wv` (`12,724` B): `b47691eafdb50fbc93e8cbe89c62be6156bfa5edd997bb0edabbb8c3c6ec5e0c`
- `work/tone_dec.wav` (`32,044` B): `7c1d53149d24cb54a92e2f22ccbefe62dc27ada4a41b33296ae641bd9f2eb8b7`
- `work/vgm_dec.wav` (`32,044` B): `7c1d53149d24cb54a92e2f22ccbefe62dc27ada4a41b33296ae641bd9f2eb8b7`
- `work/delta.xdelta` (`259` B): `40f12a0e69244a4cb03a972a61055ceaae82e8a17a03b04e7b324ba34f515bf8`
- `work/recovered.bin` (`3,800` B): `bc10212cdaa66a31b609e1056c2672ae42348298c7d3a639dd77b322b0c37d90`
- `work/counter.v` (`223` B): `42e6eb0469221521b76e8a8e5ca82cd93c0a40e2563ee6c9982dc21abdf603ab`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `46.80s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch37`: passed (`4 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 23s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch37`: passed (`4 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-879`: `PASS` (`2041` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-879`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/m12_batch37` removed inside WSL and verified absent (`CLEANUP_OK`).
