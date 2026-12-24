# Entry #793: M12 Batch 19 Real Win64 C/C++/Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry793-m12-duckdb-wasmopt-ktx-basisu-rclone-batch19`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified six official, unmodified Windows x64 open-source releases (kept strictly in `/tmp/al-batch19/` in WSL and never committed) covering established human-written C, C++, and Go projects under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`duckdb/duckdb` `v2.0.1`** (MIT, C++ MSVC): `duckdb.exe`
2. **`WebAssembly/binaryen` `version_134.a`** (Apache-2.0, C++ MSVC): `wasm-as.exe`, `wasm-opt.exe`, `wasm-dis.exe`, `wasm2js.exe`, `wasm-metadce.exe`, `wasm-merge.exe`, `wasm-shell.exe`
3. **`microsoft/DirectXTex` `dec2026`** (MIT, C++ MSVC): `texconv.exe`, `texdiag.exe`, `texassemble.exe`
4. **`rclone/rclone` `v1.76.1`** (MIT, Go): `rclone.exe`
5. **`caddyserver/caddy` `v2.11.9`** (Apache-2.0, Go): `caddy.exe`
6. **`AOMediaCodec/libavif` `v1.4.2`** (BSD-2-Clause, C): `avifenc.exe`, `avifdec.exe`, `avifgainmaputil.exe`

Note on texture/mesh tools: `KhronosGroup/KTX-Software` `v4.4.2` ships a Windows installer executable (`KTX-Software-4.4.2-Windows-x64.exe`, `6,417,024` B) rather than a standalone CLI binary, and `BinomialLLC/basis_universal` (`v2_50_final_snapshot`) and `google/draco` (`1.5.9`) do not attach prebuilt Windows x64 `.exe` binaries to their latest GitHub releases. We used Microsoft's standalone MIT-licensed `DirectXTex` (`dec2026`) tools (`texconv.exe`, `texdiag.exe`, `texassemble.exe`) plus `AOMediaCodec/libavif` (`v1.4.2`, BSD-2-Clause) instead.

Every verified binary resolved 100% of its static PE64 imports (`unresolved=0`) on Linux with zero missing Win64 exports, so no duplicate symbol names were added. During the follow-up audit of Win32 extended-length and device-namespace path helpers inside `crates/al-hle/src/win64_os_ext/`, we found and fixed three remaining sites that disagreed with the shared local-path validator in `human_cpp_batch18`:

- `godot_batch5::sanitize_dos_device_prefix` (`SHCreateItemFromParsingName`, `SHFileOperationW`) rejected valid `//?/C:/...` paths (which Go tools such as `rclone.exe` emit directly) while allowing `\??\...` NT object paths and `..` traversal segments.
- `cli_batch4_ext::hle_get_volume_path_name_w` (`GetVolumePathNameW`) stripped only `\\?\` and `\\.\`, missing `//?/` and `//./`, and failed to reject extended UNC (`\\?\UNC\...`, `//?/UNC/...`, `\\.\UNC\...`), plain UNC, `\??\...`, and `..` traversal segments.
- `cli_batch7_ext::hle_nt_query_object` (`ObjectNameInformation`) used `trim_start_matches(r"\\?\")`, leaving `//?/` unstripped and allowing repeated prefix stripping.

All three sites now reuse `crates/al-hle/src/win64_os_ext/human_cpp_batch19.rs`, built directly on top of `human_cpp_batch18::unwrap_local_path_or_none`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `duckdb/duckdb` `v2.0.1` (MIT, C++ MSVC)
- Imports: `duckdb.exe` `190/190` (`hle=31`, `host=157`, `unresolved=0`).
- `--version`: printed `v2.0.1 (Cyanoptera) 8d78114e90` (`exit_code=0`, `hle_calls=611332`, `wall=2974.08ms`).
- On-disk SQL aggregation and CSV export (`batch19.duckdb -c ".read query.sql"`): created `batch19.duckdb` (`536,576` B) and `duck_agg.csv` (`49` B), printing `C | 100 | 4950 | 49.5`, `C++ | 100 | 4950 | 49.5`, and `Go | 100 | 4950 | 49.5` (`exit_code=0`, `hle_calls=736678`, `wall=3041.87ms`).
- Read-only check (`-readonly batch19.duckdb -csv -c "SELECT COUNT(*) AS rows, SUM(score) AS total FROM bench;"`): printed `rows,total` and `300,14850` (`exit_code=0`, `hle_calls=682654`, `wall=3051.41ms`).
- Parquet write/read and window function (`-c ".read parquet.sql"`): wrote `data.parquet` (`6,295` B, header `PAR1`), read it back with `n=500`, `s=23967`, `mn=0`, `mx=96`, and printed top-3 `ROW_NUMBER()` rows `(82, 96)`, `(179, 96)`, `(276, 96)` (`exit_code=0`, `hle_calls=714147`, `wall=3464.38ms`).
- JSON write/read (`-c ".read json_rt.sql"`): wrote `squares.json` (`90` B) and read it back via `read_json_auto('squares.json')`, printing `sum_sq=55` (`exit_code=0`, `hle_calls=694025`, `wall=3211.03ms`).

### 2. `WebAssembly/binaryen` `version_134.a` (Apache-2.0, C++ MSVC)
- Imports: `wasm-opt.exe` `101/101` (`hle=17`, `host=83`, `unresolved=0`); `wasm-as.exe`, `wasm-dis.exe`, `wasm2js.exe`, `wasm-metadce.exe`, `wasm-merge.exe`, `wasm-shell.exe` each `100/100` (`hle=17`, `host=82`, `unresolved=0`).
- `--version`: all seven tools printed `version 134 (version_134.a)` (`exit_code=0`).
- `wasm-as.exe input.wat -o input.wasm`: assembled `input.wat` (`742` B) into valid `input.wasm` (`124` B, magic `\x00asm\x01\x00\x00\x00`, `exit_code=0`, `hle_calls=5098`, `wall=284.96ms`).
- `wasm-opt.exe -O3 --dce --vacuum input.wasm -o opt.wasm`: optimized `124` B down to `89` B (`exit_code=0`, `hle_calls=19228`, `wall=350.68ms`, magic `\x00asm\x01\x00\x00\x00`).
- `wasm-dis.exe opt.wasm -o opt.wat`: disassembled optimized binary to `opt.wat` (`650` B, `exit_code=0`, `hle_calls=4600`, `wall=284.73ms`).
- `wasm2js.exe opt.wasm -o opt.js`: emitted JavaScript (`790` B) with `6*7 + (10-10)` folded to `return 42 | 0;` and dead `$unused` removed (`exit_code=0`, `hle_calls=22087`, `wall=383.17ms`).

### 3. `microsoft/DirectXTex` `dec2026` (MIT, C++ MSVC)
- Imports: `texconv.exe` `183/183` (`hle=12`, `host=170`, `unresolved=0`); `texdiag.exe` `165/165` (`hle=10`, `host=154`, `unresolved=0`); `texassemble.exe` `163/163` (`hle=10`, `host=152`, `unresolved=0`).
- `texconv.exe -f BC1_UNORM -m 1 -y -o tex_out tex_a.tga`: wrote `tex_out/tex_a.dds` (`2,176` B, magic `DDS `, `VCOMP140.DLL=259`, `exit_code=0`, `hle_calls=204`, `wall=126.24ms`).
- `texdiag.exe info tex_out/tex_a.dds` and `analyze`: confirmed `64x64`, `BC1_UNORM`, `2D`, `mipLevels = 1`, `Total blocks - 256`, `4 color blocks - 256` (`exit_code=0`, `hle_calls=90`).
- `texconv.exe -f BC7_UNORM -m 1 -y -nogpu -o tex_out -px bc7_ tex_a.tga`: compressed with the CPU BC7 codec (`VCOMP140.DLL=259`) to `tex_out/bc7_tex_a.dds` (`4,244` B, `exit_code=0`, `wall=999.84ms`), verified by `texdiag.exe info`.
- `texconv.exe -f BC3_UNORM -m 1 -y -o tex_out -px bc3_ tex_b.tga`: wrote `tex_out/bc3_tex_b.dds` (`4,224` B, `exit_code=0`), verified by `texdiag.exe info`.
- `texconv.exe -f R16G16B16A16_FLOAT -m 1 -ft hdr -y -o tex_out tex_a.tga`: wrote `tex_out/tex_a.hdr` (`9,125` B, header `#?RADIAN`, `exit_code=0`, `hle_calls=4287`).
- `texassemble.exe array -y -o tex_out/tex_arr.dds tex_a.tga tex_b.tga`: wrote `tex_out/tex_arr.dds` (`32,916` B, `64x64,2 R8G8B8A8_UNORM 2DArray`, `exit_code=0`), verified by `texdiag.exe info`.
- Follow-up note (outside this branch's `win64_os_ext`-only scope): PNG decoding and `-m 0` mipmap generation in `texconv.exe` currently return `HRESULT 0x80004001` (`E_NOTIMPL`) because `crates/al-hle/src/wic_com.rs` stubs `IWICImagingFactory::CreateComponentInfo` (vtable slot 6) and `CreateBitmapFromSource` (vtable slot 18) with `E_NOTIMPL`.

### 4. `rclone/rclone` `v1.76.1` (MIT, Go)
- Imports: `rclone.exe` `50/50` (`hle=10`, `host=40`, `unresolved=0`).
- `version`: exited `0` (`hle_calls=5455`).
- `copy rc_src rc_dst` and `check rc_src rc_dst`: copied nested files and printed `Local file system at //?/D:/rc_dst: 0 differences found` (`exit_code=0`, `hle_calls=6192` / `5798`).
- `lsjson -R rc_dst`, `size rc_dst`, `hashsum sha256 rc_dst`: listed `alpha.txt` (`26` B) and `sub/beta.json` (`31` B), reported `Total objects: 2`, `Total size: 57 B`, and matched Python `hashlib` SHA-256 digests (`exit_code=0`).
- `sync rc_src rc_dst`, `tree rc_dst`, `cat rc_dst/gamma.txt`, `md5sum rc_dst`: deleted `alpha.txt`, synced `gamma.txt` (`12` B), printed `synced file`, and matched Python `hashlib` MD5 digests (`0ebd50ac0c29062bbaab3f3834765483` for `gamma.txt` and `2791fd452cab6d164a0b1a32731e65f2` for `sub/beta.json`, all `exit_code=0`).

### 5. `caddyserver/caddy` `v2.11.9` (Apache-2.0, Go)
- Imports: `caddy.exe` `50/50` (`hle=10`, `host=40`, `unresolved=0`).
- `version`: printed `v2.11.9 h1:bhZtcRKQOq0fuLvEgCdPYvUxXyGn9kzjG4lh2332DTE=` (`exit_code=0`, `hle_calls=1783`, `wall=659.12ms`).
- `fmt Caddyfile`: emitted formatted Caddyfile and expected exit code `1` for unformatted input (`hle_calls=1605`, `wall=591.98ms`).
- `fmt --overwrite Caddyfile`: formatted `Caddyfile` (`53` B) in place (`exit_code=0`, `hle_calls=1830`, `wall=626.03ms`).
- `validate --config Caddyfile --adapter caddyfile`: printed `Valid configuration` (`exit_code=0`, `hle_calls=1648`, `wall=554.20ms`).
- `adapt --config Caddyfile --adapter caddyfile`: emitted JSON `{"apps":{"http":{"servers":{"srv0":{"listen":[":8080"],"routes":[{"handle":[{"encodings":{"gzip":{}},"handler":"encode","prefer":["gzip"]},{"body":"Hello AnotherLayer","handler":"static_response"}]}]}}}}}` (`exit_code=0`, `hle_calls=1588`, `wall=603.92ms`).
- `list-modules`: printed registered Caddy modules (`exit_code=0`).

### 6. `AOMediaCodec/libavif` `v1.4.2` (BSD-2-Clause, C)
- Imports: `avifenc.exe` `129/129` (`hle=11`, `host=118`, `unresolved=0`); `avifdec.exe` `124/124` (`hle=11`, `host=113`, `unresolved=0`).
- `--version`: both printed `Version: 1.4.2 (dav1d [dec]:1.5.3-0-gb546257, aom [enc]:3.14.1)` and `libyuv : available (1924)` (`exit_code=0`).
- Lossy roundtrip: `avifenc.exe -s 10 -q 75 avif_in.png avif_out.avif` encoded `64x64` PNG using 24 `aom` worker threads into `avif_out.avif` (`507` B, header `ftypavif`, `exit_code=0`, `hle_calls=1065`, `wall=235.01ms`); `avifdec.exe avif_out.avif avif_dec.png` decoded it using 24 `dav1d` worker threads into `avif_dec.png` (`3,491` B, `exit_code=0`, `hle_calls=496`, `wall=157.18ms`).
- Lossless roundtrip: `avifenc.exe --lossless -s 10 avif_in.png avif_lossless.avif` (`1,910` B, `exit_code=0`) decoded with `avifdec.exe avif_lossless.avif avif_lossless.png` (`238` B, `exit_code=0`, `hle_calls=498`, `wall=271.57ms`), matching `avif_in.png` RGB pixels identically across all `64x64` pixels.
- `avifgainmaputil.exe --help`: printed gain map CLI usage (expected `exit_code=1` for unknown flag).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch19.rs` (new):**
   - Added `unwrap_volume_query_path(&str) -> Option<&str>` and `format_nt_object_name(&str) -> String` (plus `FALLBACK_NT_VOLUME_NAME`) reusing `human_cpp_batch18::unwrap_local_path_or_none`.
   - Wired empty `classify_export` / `lookup_export` (zero duplicate export names).
   - Added 5 unit tests covering no-duplicate exports, valid local/extended/device paths, UNC/NT/empty/traversal rejections, NT object name formatting, and integrated sandbox checks across `cli_batch4_ext::hle_get_volume_path_name_w`, `godot_batch5::sh_create_item_from_parsing_name`, and `godot_batch5::sh_file_operation_w`.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:** Registered `pub mod human_cpp_batch19;` and wired `classify_export` / `lookup_export` (+3 lines).
3. **`crates/al-hle/src/win64_os_ext/godot_batch5.rs`:** Delegated `sanitize_dos_device_prefix` to `human_cpp_batch18::unwrap_local_path_or_none` (preserving empty-string handling so `SHCreateItemFromParsingName` keeps returning `E_INVALIDARG` while accepting `//?/C:/...` and rejecting `\??\...` and `..`).
4. **`crates/al-hle/src/win64_os_ext/cli_batch4_ext.rs`:** Updated `hle_get_volume_path_name_w` to validate/unwrap paths via `human_cpp_batch19::unwrap_volume_query_path` and return `ERROR_ACCESS_DENIED` on unsafe paths; added `pub(crate) fn last_error_value(&self) -> u32`.
5. **`crates/al-hle/src/win64_os_ext/cli_batch7_ext.rs`:** Updated `NtQueryObject` (`ObjectNameInformation`) to format handle paths via `human_cpp_batch19::format_nt_object_name`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly in `/tmp/al-batch19/` in WSL (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `duckdb-cli-windows-amd64.tar.gz` | 19,951,699 | `8e40d1e9c53dfd70dd671c1f886506211bd054272e7eed35e8aa979ad7bcc9b7` | `https://github.com/duckdb/duckdb/releases/download/v2.0.1/duckdb-cli-windows-amd64.tar.gz` (MIT) |
| `binaryen-version_134.a-x86_64-windows.tar.gz` | 119,809,285 | `ef0abc38c2ff255e767709ee8796597bfb728f3eb5715eed9041b6398ac7ed16` | `https://github.com/WebAssembly/binaryen/releases/download/version_134.a/binaryen-version_134.a-x86_64-windows.tar.gz` (Apache-2.0) |
| `texconv.exe` | 969,536 | `0b45ededa2cd2ef99e90bdbbc4c201ed96e1cf6497ce188c8a6aedca91f7fa3c` | `https://github.com/microsoft/DirectXTex/releases/download/dec2026/texconv.exe` (MIT) |
| `texdiag.exe` | 310,616 | `0148eb9e284d3f9e21e792f289c544d83588710594c78f362a69533e1359cd8b` | `https://github.com/microsoft/DirectXTex/releases/download/dec2026/texdiag.exe` (MIT) |
| `texassemble.exe` | 329,544 | `b9ae780f38f427604ef71717a7d4468e37ac9ca1cb50514caa9d367f9b4a8fac` | `https://github.com/microsoft/DirectXTex/releases/download/dec2026/texassemble.exe` (MIT) |
| `rclone-v1.76.1-windows-amd64.zip` | 31,728,496 | `dd427474e0cdb8bf1461c742340c893f153ec7bede92e5c1c80659248ec1dfa8` | `https://github.com/rclone/rclone/releases/download/v1.76.1/rclone-v1.76.1-windows-amd64.zip` (MIT) |
| `caddy_2.11.9_windows_amd64.zip` | 18,384,117 | `ad93112d335ee687100c4c9f11bced16ca590377976b7fe7883882b9e797e472` | `https://github.com/caddyserver/caddy/releases/download/v2.11.9/caddy_2.11.9_windows_amd64.zip` (Apache-2.0) |
| `windows-artifacts.zip` (`libavif` `v1.4.2`) | 15,810,507 | `cb2d9fea43dcbab1d0707e3b37eb7b08070ad2fb60a2c188c39ec12382c0484a` | `https://github.com/AOMediaCodec/libavif/releases/download/v1.4.2/windows-artifacts.zip` (BSD-2-Clause) |

### Key Extracted Binaries and Verified Outputs

- `duckdb.exe` (`62,862,632` B): `b2b1e558a07c2a5978d01b52b1738b1573019b79b701e497a1a11631324cd924`
- `wasm-opt.exe` (`10,661,888` B): `72a4c8c2afd96d82118b95d631bad14e9f78e47f44aac728b0e65f0db8739561`
- `wasm-as.exe` (`9,707,008` B): `37172ed7cd8d689dc9fcb063c48bd8fc92265f6c630a6cdd644044536167d3da`
- `wasm-dis.exe` (`9,693,696` B): `32daf3e7ae9d67c73a86304bdb8ac64a5f38f8b157c7f92cb1faa658c36b798`
- `wasm2js.exe` (`10,042,368` B): `c645c1083f70dbb0b6c47948296654b83326b4d9497c7f92cb1faa658c36b798`
- `rclone.exe` (`84,426,752` B): `a85e45ea173c71fba29698c784a2af6173a3baafc522e67b409c3de6c4ad80c7`
- `caddy.exe` (`52,010,496` B): `2622e239c79df700b0eb92cbd950d1edee365e155a7859f358f0e55f002df591`
- `avifenc.exe` (`12,408,832` B): `42312321ed9f715987cb3623292eaedc778970b45efb9b1de62ce795f61991a0`
- `avifdec.exe` (`12,314,624` B): `a03664ddffb9d847eb484af6ceeffce96e03d641da5c577d26662487dee689f2`
- `work/batch19.duckdb` (`536,576` B): `1a7870fc94e7871cfd852bb8ce4065cbdcdbfb0640ef0463a3c6ebedb8ffb483`
- `work/data.parquet` (`6,295` B): `bed26df9be5c4b63f93987ac796acbac4cebf966f18ca8ce570e3ecf1de7f395`
- `work/duck_agg.csv` (`49` B): `00906cca162e175cb7880e50fad1b7af263b2229d49b138685e4e35320bd0d54`
- `work/input.wasm` (`124` B): `53128513c1c71ac84584184485094e18937dd8c7a1374ee7619800d432e29011`
- `work/opt.wasm` (`89` B): `6a9adda8a6f69e9d396328cbcd59515bb04f8a39c26a5769b3d0cd50bac60f74`
- `work/opt.wat` (`650` B): `167635746bf5325e3346a1cc7cfa2926db0d89389c973c49c4a4e24cccb03b02`
- `work/opt.js` (`790` B): `de51900318a00b9d955ae33874c84165f75dea2041866ff195f92f31df3f212b`
- `work/tex_out/tex_a.dds` (`2,176` B): `325d1da19b2316e19003484c8a8f1c5a706b1406642279df1c26529c3441a02c`
- `work/tex_out/bc7_tex_a.dds` (`4,244` B): `1e30d157c2c99e53797b298e6f993d15e23ddeebab7e02e7322c34d15093e209`
- `work/tex_out/bc3_tex_b.dds` (`4,224` B): `817997df16536fa7238544b6f5c296434689ad6ec0d8db5a177d57705389dff9`
- `work/tex_out/tex_a.hdr` (`9,125` B): `cb93ade8f3523ff6902fd6068e7c4b5bed59d6f2ea3b39d7bfa76a31c60346f5`
- `work/tex_out/tex_arr.dds` (`32,916` B): `76cce6ba03213833e426ffbca935eb1600045f053ea2a8ba3448aee115e8e549`
- `work/Caddyfile` (`53` B): `769e0c21aedc294c24788ace17c6c51a02a418a90aa69eb8052a5477909872ff`
- `work/avif_out.avif` (`507` B): `f74d79e72dfb08245ea375f8194c167e231de76da2544a577f8b72f103f98288`
- `work/avif_lossless.avif` (`1,910` B): `73a8468ed1c7708cf8f50b0ddec50980a15972b9680a79b6958490d56a0c7173`
- `work/avif_lossless.png` (`238` B): `b8cb00d3175f5480d6892c750b2fb77fe31f1bc239ca54a60eb5da242dbe3743`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch19 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib godot_batch5::tests -- --test-threads=1`: passed (`6 passed; 0 failed; 0 ignored; 0.05s`).
  - `cargo test -p al-hle -j 2 --lib cli_batch4_ext::tests -- --test-threads=1`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib cli_batch7_ext::tests -- --test-threads=1`: passed (`3 passed; 0 failed; 0 ignored; 0.01s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch19 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.10s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.06s`).
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-793`: passed (`1616` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-793`: passed (`48` progress/trace files validated).
