# Entry #822: M12 Batch 25 Real Win64 C, C++, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry822-m12-batch25-real-cpp-go-win32-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified **12 strictly permissive (MIT / Apache-2.0 / BSD-2-Clause)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/tmp/al_batch25/` in WSL and never committed) spanning real human-written C, C++ MSVC, C MinGW, and Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`castano/nvidia-texture-tools` `2.1.2`** (MIT, C++ MSVC): `nvcompress.exe`, `nvdecompress.exe`, `nvtt.dll`
2. **`uclouvain/openjpeg` `v2.5.4`** (BSD-2-Clause, C MSVC): `opj_compress.exe`, `opj_decompress.exe`, `opj_dump.exe`, `openjp2.dll`
3. **`ebiggers/libdeflate` `v1.27`** (MIT, C MinGW): `gzip.exe`, `gunzip.exe`, `checksum.exe`, `libdeflate.dll`
4. **`etcd-io/etcd` `v3.7.5`** (Apache-2.0, Go): `etcdctl.exe`, `etcdutl.exe`, `etcd.exe`
5. **`aquasecurity/trivy` `v0.77.0`** (Apache-2.0, Go): `trivy.exe`
6. **`anchore/grype` `v0.124.0`** (Apache-2.0, Go): `grype.exe`
7. **`charmbracelet/glow` `v3.1.0`** (MIT, Go): `glow.exe`
8. **`charmbracelet/gum` `v2.0.2`** (MIT, Go): `gum.exe`
9. **`schollz/croc` `v11.7.5`** (MIT, Go): `croc.exe`
10. **`pocketbase/pocketbase` `v0.40.6`** (MIT, Go): `pocketbase.exe`
11. **`ko-build/ko` `v0.19.2`** (Apache-2.0, Go): `ko.exe`
12. **`jesseduffield/lazydocker` `v0.25.2`** (MIT, Go): `lazydocker.exe`

Also checked and excluded from the permissive pass count:
- **`tukaani-project/xz` `v5.8.5`** (`xz.exe`, `xzdec.exe`, `liblzma.dll`): `COPYING.txt` notes optional GNU LGPLv2.1+ `getopt_long` linkage in CLI tools and GPLv2+ scripts, so it was skipped from the live pass count.
- **`yasm/yasm` `v1.3.0`** (BSD-2/3, C MSVC 2010): `yasm.exe` imports 73 symbols from legacy `MSVCR100.dll` (not yet mapped in `win64_os_ext`).

Prior batches (`05*` through `08*`) were checked first; `zstd`, `lz4`, `slang`, `spirv-tools`, `qpdf`, `flac`/`metaflac`, `buf`, `grpcurl`, `promtool`, `syft`, `libjxl`, `premake5`, `wabt`, `directxmesh`, `assimp`, and `go-task` were skipped as already covered in earlier entries.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch25.rs`)

Implemented **6 missing Win64 exports** (zero duplicates with earlier batches), unlocking **`nvcompress.exe`**, **`nvdecompress.exe`**, and side-by-side **`nvtt.dll`**:

- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`, 5 exports):**
  - `_fseek_nolock`: delegates to `crt_gdi_ext::hle_crt_fseek` (sharing active runtime hooks and standalone `crt_gdi` stream table; Win64 LLP64 `long` is 32-bit signed).
  - `_ftell_nolock`: delegates to `crt_gdi_ext::hle_crt_ftell`.
  - `_fread_nolock`: reads via `crt_gdi_ext::active_hooks().stream_read_byte` or `crt_gdi.read_local_stream`, honoring `checked_mul` overflow checks, `unget_buf`, EOF/error flags, and whole-element return counts.
  - `_fwrite_nolock`: writes via `godot_msvcrt_gdi_final::active_hooks().stream_write` (synchronous unbuffered writes) or `crt_gdi.write_local_stream`, honoring `checked_mul` overflow checks and element counts.
  - `_fclose_nolock`: removes standalone `crt_gdi` streams directly; for active runtime-hooked streams, validates membership via `stream_exists` and returns `0` (or `-1` with `EBADF` for unknown/null streams).
- **`dbghelp.dll` (1 export, `HleStubbed`):**
  - `SymGetSymFromAddr64`: matches `godot_batch2::hle_sym_from_addr`, zeroes `*pdwDisplacement`, clears `IMAGEHLP_SYMBOL64` fields (`Address`, `Size`, `Flags`, `Name[0]`) when `SizeOfStruct >= 0x20`, sets `ERROR_NOT_FOUND` (`1168`), and returns `0`.

Also exposed minimal `pub(crate)` accessors in `crates/al-hle/src/win64_os_ext/crt_gdi_ext.rs` (`active_hooks`, `read_local_stream`, `write_local_stream`, `close_local_stream`, `set_local_errno`) and `crates/al-hle/src/win64_os_ext/godot_msvcrt_gdi_final.rs` (`active_hooks`), and wired `human_cpp_batch25` into `classify_win64_os_symbol`, `"msvcrt.dll" | "ucrtbase.dll" | "gdi32.dll"`, and `"winmm.dll" | "dbghelp.dll" | ...` in `crates/al-hle/src/win64_os_ext/mod.rs`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/tmp/al_batch25/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `castano/nvidia-texture-tools` `2.1.2` (MIT, C++ MSVC)
- Side-by-side `nvtt.dll` loaded dynamically (`114/114` symbols covered, `0` unresolved after batch 25 exports).
- `nvcompress.exe -help`: printed full CLI usage (`exit_code=1`, expected for unrecognized `-help`, `hle_calls=60`, `wall=1146.52ms`).
- `nvcompress.exe -bc1 -fast test.tga test_bc1.dds`: compressed `64x64` 24-bit TGA (`12,306` B) to valid `DDS ` `DXT1` `test_bc1.dds` (`2,872` B, `7` mips, `256/256` nonzero blocks, `254/256` unique blocks; corner RGB565 endpoints match input TGA; `exit_code=0`, `hle_calls=752`, `wall=158.00ms`).
- `nvcompress.exe -bc3 -fast test.tga test_bc3.dds`: compressed to valid `DDS ` `DXT5` `test_bc3.dds` (`5,616` B, `7` mips; `exit_code=0`, `hle_calls=752`, `wall=64.53ms`).
- `nvdecompress.exe test_bc1.dds test_dec.tga`: exited `0` and emitted `test_dec.tga` (`12,306` B, `hle_calls=46`, `wall=51.79ms`). See follow-up note below on repeated rows during decoding.

### 2. `uclouvain/openjpeg` `v2.5.4` (BSD-2-Clause, C MSVC)
- Side-by-side `openjp2.dll` loaded dynamically (`66/66` symbols covered, `0` unresolved).
- `opj_compress.exe -i test.ppm -o test.jp2 -r 10`: encoded `64x64` P6 PPM (`12,301` B) to valid JP2 `test.jp2` (`1,244` B, signature `0000000c6a5020200d0a870a`, `exit_code=0`, `hle_calls=2524`, `wall=59.95ms`).
- `opj_dump.exe -i test.jp2`: decoded main header (`x0=0, y0=0, x1=64, y1=64, numcomps=3, prec=8`, `exit_code=0`, `hle_calls=251`, `wall=126.84ms`).
- `opj_decompress.exe -i test.jp2 -o test_dec.ppm`: exited `0` and wrote `test_dec.ppm` (`19,069` B, `hle_calls=13341`, `wall=169.59ms`). See follow-up note below on UTF-8 byte expansion.

### 3. `ebiggers/libdeflate` `v1.27` (MIT, C MinGW)
- Imports: `gzip.exe` `71/71`, `gunzip.exe` `71/71`, `checksum.exe` `73/73`, `libdeflate.dll` `31/31` (all `unresolved=0`).
- `checksum.exe payload.txt`: printed `afd21fa1 "payload.txt"` (exact CRC-32 match against Python `zlib.crc32`, `exit_code=0`, `hle_calls=14`, `wall=106.27ms`).
- `checksum.exe -A payload.txt`: printed `54c145a6 "payload.txt"` (exact Adler-32 match against Python `zlib.adler32`, `exit_code=0`, `hle_calls=16`, `wall=129.54ms`).
- `gzip.exe -k -f -9 payload.txt`: compressed `16,384` B payload to `payload.txt.gz` (`165` B, `exit_code=0`, `hle_calls=35`, `wall=121.96ms`).
- `gunzip.exe -c payload.txt.gz`: exited `0` and emitted all `16,384` bytes matching `payload.txt` byte-for-byte.

### 4. `etcd-io/etcd` `v3.7.5` (Apache-2.0, Go)
- Imports: `etcdctl.exe` `48/48`, `etcdutl.exe` `48/48`, `etcd.exe` `50/50` (all `unresolved=0`).
- `etcdctl.exe version`: `etcdctl version: 3.7.5`, `API version: 3.7` (`exit_code=0`, `hle_calls=624`, `wall=363.03ms`).
- `etcdutl.exe version`: `etcdutl version: 3.7.5`, `API version: 3.7` (`exit_code=0`, `hle_calls=1847`, `wall=334.24ms`).
- `etcd.exe --version`: `etcd Version: 3.7.5`, `Git SHA: fa584c3`, `Go Version: go1.26.12`, `Go OS/Arch: windows/amd64` (`exit_code=0`, `hle_calls=1596`, `wall=280.82ms`).

### 5. `aquasecurity/trivy` `v0.77.0` (Apache-2.0, Go)
- Imports: `48/48` (`unresolved=0`, `762,932` relocs, `162,751` SEH entries).
- `--version`: printed `Version: 0.77.0` (`exit_code=0`, `hle_calls=2754`, `wall=1565.20ms`).
- `fs --offline-scan --skip-db-update --scanners secret --format json --output trivy_report.json trivy_scan_dir`: scanned directory offline and emitted valid JSON `trivy_report.json` (`235` B, `SchemaVersion: 2`, `Trivy.Version: 0.77.0`, `ArtifactName: trivy_scan_dir`, `exit_code=0`, `hle_calls=3396`, `wall=1583.62ms`).

### 6. `anchore/grype` `v0.124.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `418,062` relocs, `78,671` SEH entries).
- `version`: printed `grype` `0.124.0`, `go1.27.5`, `Syft Version: v1.58.0`, `Supported DB Schema: 6` (`exit_code=0`, `hle_calls=1894`, `wall=908.04ms`).

### 7. `charmbracelet/glow` `v3.1.0` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `79,128` relocs).
- `--version`: printed `glow version 3.1.0 (6ede681)` (`exit_code=0`, `hle_calls=1243`, `wall=328.75ms`).
- `-w 60 -s notty sample.md`: exited `0` (`hle_calls=1275`, `wall=290.05ms`).

### 8. `charmbracelet/gum` `v2.0.2` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `55,706` relocs).
- `--version`: printed `gum version v2.0.2 (879f048)` (`exit_code=0`, `hle_calls=2262`, `wall=246.88ms`).
- `style --border rounded Batch25OK`: rendered rounded Unicode border box containing `Batch25OK` (`exit_code=0`, `hle_calls=4897`, `wall=283.53ms`).

### 9. `schollz/croc` `v11.7.5` (MIT, Go)
- Imports: `50/50` (`unresolved=0`, `124,418` relocs).
- `--version`: printed `croc version 11.7.5` (`exit_code=0`, `hle_calls=652`, `wall=410.70ms`).

### 10. `pocketbase/pocketbase` `v0.40.6` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `112,050` relocs).
- `--version`: printed `pocketbase.exe version 0.40.6` (`exit_code=0`, `hle_calls=639`, `wall=435.56ms`).

### 11. `ko-build/ko` `v0.19.2` (Apache-2.0, Go)
- Imports: `48/48` (`unresolved=0`, `184,764` relocs).
- `version`: printed `0.19.2` (`exit_code=0`, `hle_calls=1297`, `wall=472.08ms`).

### 12. `jesseduffield/lazydocker` `v0.25.2` (MIT, Go)
- Imports: `46/46` (`unresolved=0`, `64,022` relocs).
- `--version`: printed `Version: 0.25.2`, `Commit: 7e7aadc2071d58031bf2daafca1fbd4093efc23f`, `OS: windows`, `Arch: amd64` (`exit_code=0`, `hle_calls=510`, `wall=174.81ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`opj_decompress.exe` binary PPM byte encoding:** `test_dec.ppm` grew from `12,301` B to `19,069` B because pixel bytes `>= 0x80` were UTF-8 encoded (e.g., `0xF5` -> `0xC3 0xB5`). Worth inspecting raw `%c` byte emission in `crates/al-runtime/src/linux64_exec.rs` (`format_crt_printf`).
2. **`nvdecompress.exe` repeated row decoding:** While `nvcompress.exe` writes accurate `test_bc1.dds` (`254/256` unique DXT1 blocks and accurate corner RGB565 endpoints), `nvdecompress.exe` repeated decoded block `(0, 0)` across rows `0..62` (both with and without `-nomips`). Worth tracing `nvtt.dll` DDS stream reading in `al-runtime`.
3. **`libdeflate` `gunzip.exe -k -f` unlink message & `gzip.exe` timestamp warning:** `gunzip.exe -k -f payload.txt.gz` exited `1` with `Unable to delete "payload.txt": No such file or directory` (while `gunzip.exe -c` succeeded byte-for-byte), and `gzip.exe` printed `unable to preserve timestamps: No error` while writing a valid `165` B archive.
4. **`yasm.exe` (`v1.3.0`) legacy `MSVCR100.dll`:** Needs 73 `MSVCR100.dll` CRT exports mapped in `win64_os_ext` to launch.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly under `/tmp/al_batch25/` in WSL (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `nvtt.zip` | 2,796,811 | `2c45abb4fc6afe7eaf8cc5513f6464d8556e0fcf1b8fc19152d0e3a9321f0e74` | `https://github.com/castano/nvidia-texture-tools/releases/download/2.1.2/nvidia-texture-tools-2.1.2-win.zip` (MIT) |
| `openjpeg.zip` | 1,508,992 | `655f6111449da83f5424f76d74873116bc01ce50cc10361d2b0b4667c3e5e8c3` | `https://github.com/uclouvain/openjpeg/releases/download/v2.5.4/openjpeg-v2.5.4-windows-x64.zip` (BSD-2-Clause) |
| `libdeflate.zip` | 438,415 | `f83d4ed8865b7b57bee8400d4039384cd0582ac2d9619ef6751485494fadb045` | `https://github.com/ebiggers/libdeflate/releases/download/v1.27/libdeflate-1.27-windows-x86_64-bin.zip` (MIT) |
| `etcd.zip` | 24,518,734 | `48c4cf4a13823cef7715c13de14e1709c555476c3eb5d47944fcb942ee926b4b` | `https://github.com/etcd-io/etcd/releases/download/v3.7.5/etcd-v3.7.5-windows-amd64.zip` (Apache-2.0) |
| `trivy.zip` | 54,285,569 | `a9edb7f1fa8cc1617368dc9012a949448f37e0649f3995028bf15d0915115ceb` | `https://github.com/aquasecurity/trivy/releases/download/v0.77.0/trivy_0.77.0_windows-64bit.zip` (Apache-2.0) |
| `grype.zip` | 32,012,927 | `e9d699622f579ee1b0d59b2bac2a1acdde839a47f7fe38226310c694c278bcbb` | `https://github.com/anchore/grype/releases/download/v0.124.0/grype_0.124.0_windows_amd64.zip` (Apache-2.0) |
| `glow.zip` | 8,185,670 | `343b25c1d1942b42713822a5fcfdfe39fba2eb9059e190729c5d45e0307990ff` | `https://github.com/charmbracelet/glow/releases/download/v3.1.0/glow_3.1.0_Windows_x86_64.zip` (MIT) |
| `gum.zip` | 5,093,719 | `0397091dec9b4e8f00e02b90fd3eb07bf45acabbdb61d67437950f18e03a8b79` | `https://github.com/charmbracelet/gum/releases/download/v2.0.2/gum_2.0.2_Windows_x86_64.zip` (MIT) |
| `croc.zip` | 13,421,647 | `5cf2b6903f8eff22d4f75d565a012380c6af6d7e91ea1c441bcf34d213cd0372` | `https://github.com/schollz/croc/releases/download/v11.7.5/croc_v11.7.5_Windows-64bit.zip` (MIT) |
| `pocketbase.zip` | 13,009,601 | `33a2a1d255cadded77346fc7f5de37dca21ba4bad0d9cae0235a50b3b703d6d9` | `https://github.com/pocketbase/pocketbase/releases/download/v0.40.6/pocketbase_0.40.6_windows_amd64.zip` (MIT) |
| `ko.tar.gz` | 14,186,299 | `e2f8c724cda00032053bfbffbc87f73a209d40180c8e7ba01124a8fddadc7240` | `https://github.com/ko-build/ko/releases/download/v0.19.2/ko_0.19.2_Windows_x86_64.tar.gz` (Apache-2.0) |
| `lazydocker.zip` | 5,057,965 | `facae8869c1bf144468191c563002162273a2c2761f052659170530cae3fa8a9` | `https://github.com/jesseduffield/lazydocker/releases/download/v0.25.2/lazydocker_0.25.2_Windows_x86_64.zip` (MIT) |
| `yasm.exe` (excluded: legacy `MSVCR100.dll`) | 624,640 | `d160b1d97266f3f28a71b4420a0ad2cd088a7977c2dd3b25af155652d8d8d91f` | `https://github.com/yasm/yasm/releases/download/v1.3.0/yasm-1.3.0-win64.exe` (BSD-2/3) |
| `xz.zip` (excluded: optional LGPLv2.1+ `getopt_long`) | 1,103,678 | `af1b1e7a2fab7bece9ea8d3d65e8d944de572db079253ed0ce356fa95b2e4264` | `https://github.com/tukaani-project/xz/releases/download/v5.8.5/xz-5.8.5-windows.zip` (0BSD / LGPLv2.1+) |

### Key Extracted Binaries and Verified Outputs

- `nvcompress.exe` (`275,456` B): `a58fc3192cc92cb1d5db5603e5bf27913eb2be1f468b48aba0ebfd548d8d7a9b`
- `nvdecompress.exe` (`182,784` B): `f95d0221c4f49d74d9c200356ecd06044eec39ec20f929309fa9f1b1e8405c99`
- `nvtt.dll` (`738,304` B): `41f4f3fd8a9b33baa2e59757344507e849dff4e8db440ee6850d81f3e89cfd81`
- `opj_compress.exe` (`698,880` B): `f09fa59016677a6dd42b244d40ff01cd17f1fabab7b7730c7c42c25fcd8176df`
- `opj_decompress.exe` (`645,120` B): `03057d12eee9882ffb9d6add3a4e815c1830910d20d3871c7b08055b02453ced`
- `opj_dump.exe` (`450,560` B): `8f348412770d0860de009ecef3d18749c95c6df6060e6cc9e8f5e15c31896998`
- `openjp2.dll` (`360,448` B): `4e5261df72ca0702b2de0bac29d772e86a316a24373e16aaf6aec84c7081aeb9`
- `gzip.exe` (`117,262` B): `9051dbf65e8926f79050eb05773f57050ea057ad14f4cfe9efe9faef182bb927`
- `gunzip.exe` (`117,262` B): `9051dbf65e8926f79050eb05773f57050ea057ad14f4cfe9efe9faef182bb927`
- `checksum.exe` (`131,598` B): `f0b8ae8d247ea6a6e5f571e336908354290315514e533cb997a90da055cf88bd`
- `libdeflate.dll` (`108,046` B): `a9b36be23b032c9b462bfa90fc46a34fe4c32617d86ce3a4d777968997913265`
- `etcdctl.exe` (`17,430,016` B): `aa3c86814f2b77024f49737fe03a5e4d6d0865bfb85c6aa7d7bf420c6e1ac0b1`
- `etcdutl.exe` (`17,178,624` B): `629b4290547b65ae7ec51ec85a6a1ba10de0474c46c85eac7dcbe5ca9605bd84`
- `etcd.exe` (`25,506,816` B): `0ebdedb5b68294bb33d30dae946ae61413e8663fd87a74084401c6f334efe4a6`
- `trivy.exe` (`180,930,048` B): `74620b113b62939febd6c6665a211edec41ad9692d5685ec19c474eef3c161a6`
- `grype.exe` (`93,919,744` B): `c4c73c014f1ba71954989b3baf033164c7207744a6b4ab6e6f485f6d7329be29`
- `glow.exe` (`21,945,344` B): `5183f31173e0f319939bd5f5ea513d2b7c569e788e90b1b1cbddf68083864268`
- `gum.exe` (`14,651,392` B): `cd1cb7c44ccf5c19535c98d2afc55e677dda3023c9662af9322176f9e9f9835f`
- `croc.exe` (`25,033,504` B): `92af85d1586c4601893b63089bb2b9b6c9526cbd08dbfbcc025e21ff7c86e06d`
- `pocketbase.exe` (`34,017,792` B): `f989904748025629498ddd1cd3ec0a10060a085adf0446fe4aed03f32290350d`
- `ko.exe` (`38,537,216` B): `1b1588ba8096af2ffd338537a5b18d5f5b38d06cd26fff218efc433ee7857c80`
- `lazydocker.exe` (`13,271,552` B): `eb80bc1c504d74d98053d49e4b8b5cfc66d972ec627b0fc798147aaa096ecd1d
- `work/test_bc1.dds` (`2,872` B): `84a1e75fe675e3e6767d41f8d0df563efa289c383cc9e48272123c9e17f0e8ca`
- `work/test_bc3.dds` (`5,616` B): `2019b3a4c5fe0b78a389a32a4c44d7cba13780f9d1d58a9700b39faf792f6b97`
- `work/test_dec.tga` (`12,306` B): `cd167939b6776d017f848986e1ae2d7475e2c243dadf07ab1dc12f7341279f9f`
- `work/test.jp2` (`1,244` B): `5b3eb71ebcb54f9ce7e70f6aa598afc92dbb0b70d3e73cad474148f956e5f3d9`
- `work/test_dec.ppm` (`19,069` B): `36d5217a3c7131004a29aa0678d06ee8b4c236bbf93ef36bd1f8e690c9f1c1b1`
- `work/payload.txt` (`16,384` B): `dd05f41f75795df31cba9252676b5d2738959dabbede64b94141638351c03f11`
- `work/payload.txt.gz` (`165` B): `58bb4fd95c9f87b0fe4883d3ed40507acad1c87a6797176ef7decc2ee6bb46d2`
- `work/trivy_report.json` (`235` B): `fc45283e4f6d5c289c6481036b83005b07a77484be4292ebd1fce4e4ed90e8fa`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib -j 4 -- -D warnings`: passed (`0` code warnings).
  - `cargo test -p al-hle -j 4 --lib human_cpp_batch25`: passed (`4 passed; 0 failed; 0 ignored; 0.01s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --lib -j 2 -- -D warnings`: passed (`0` warnings).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch25`: passed (`4 passed; 0 failed; 0 ignored; 0.09s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.04s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-822`: passed (`1770` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-822`: passed (`48` progress/trace files validated).
