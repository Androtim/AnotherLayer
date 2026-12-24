# Entry #785: M12 Luau, OptiPNG, yq, and minisign Batch 17

**Date:** 2026-12-24
**Branch:** `entry785-m12-luau-optipng-fossil-minisign-batch17`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified official, unmodified Windows x64 open-source releases (stored strictly in `/tmp/al_test_785/` in WSL, never committed) across diverse human-written native toolchains (C++ MSVC VM/JIT/typechecker, C MinGW-w64 PNG optimizer, Go YAML processor, C post-quantum SLH-DSA signature tool, plus bonus checks of `age`, `jq`, `zstd`, `duckdb`, and `protoc`) under `al-run --exec <exe> --no-gpu` on Linux (WSL).

Note on tool selection: `fossil-scm.org` placed its download pages behind a JavaScript proof-of-work browser verification gate, so we respected that gate and used `mikefarah/yq` `v4.55.1` (MIT) as permitted in the task scope alongside `luau-lang/luau` `0.751` (MIT), `OptiPNG` `7.9.1` (Zlib), and `jedisct1/minisign` `2.0.1` (ISC), plus bonus runs of `FiloSottile/age` `v1.4.0` (BSD-3-Clause), `jqlang/jq` `jq-1.8.2` (MIT), `meta/zstd` `v1.6.0` (BSD-3-Clause), `duckdb/duckdb` `v2.0.1` (MIT), and `protocolbuffers/protobuf` `v37.1` (BSD-3-Clause).

All 4 primary suites (and all 5 bonus tools) already achieved 100% static import coverage (`unresolved=0`) on Linux, so no duplicate export names were added. During live testing and cross-module audit inside `crates/al-hle/src/win64_os_ext/`, we found inconsistent handling of Win32 extended-length local path prefixes (`\\?\` / `//?/`) and UNC/traversal rejection across five CRT file helpers:
- `cli_batch2_ext::CliBatch2State::resolve_host_path` (`_waccess`) unwrapped `\\?\` and `//?/` and rejected `UNC`, `\??\`, and `..`.
- `crt_gdi_ext::CrtGdiSandboxState::resolve_guest_to_host` (`_wstat64`, `_wfopen_s`) used `trim_start_matches(r"\\?\")` and `trim_start_matches(r"\??\")`, missing `//?/` and failing to reject `\\?\UNC\...`, plain UNC paths, and `..`.
- `godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalState::resolve_guest_to_host` rejected valid local `\\?\` and `//?/` paths outright with `EACCES`.
- `ucrt_cli_ext::hle_crt_stat64` (`_stat64`) neither unwrapped `\\?\` / `//?/` nor rejected `UNC`, `\??\`, or `..` before passing paths to `normalize_win_or_posix_fullpath`.
- `cli_batch8_ext::hle_crt_wopen` (`_wopen`) passed raw `\\?\` / `//?/` directly into `VfsRouter::resolve_guest_path`, rejecting valid local extended-length paths.

We unified all five helpers behind one shared, allocation-free function `human_cpp_batch17::unwrap_extended_local_path` so valid local `\\?\` and `//?/` paths work consistently while empty/NUL (`ENOENT=2`), `UNC` (case-insensitive), `\??\`, plain `\\server\share` / `//server/share`, and `..` traversal segments (`EACCES=13`) are uniformly rejected.

### Follow-Up Findings Outside File Scope

1. **`luau.exe` `pcall` / `xpcall` (`al-runtime`):** Running `pcall(function() error("boom_785") end)` exited with `exit_code=3765269347 (0xe06d7363) via CxxThrowException(.?AVlua_exception@@)`. Because `_CxxThrowException` dispatch lives in `crates/al-runtime/src/linux64_exec.rs` (outside our strict file scope), this is logged as a follow-up item for `al-runtime`.
2. **`protoc.exe` absolute `-I` / `--cpp_out` paths (`al-runtime` / VFS mount behavior):** Relative `-I. --cpp_out=pb person.proto` and `-Iwork --cpp_out=work/pb work/person.proto` both succeeded (`exit_code=0`), generating valid `person.pb.h` and `person.pb.cc`, while absolute `-I/tmp/al_test_785/work`, `-IZ:/tmp/al_test_785/work`, and `-IC:/tmp/al_test_785/work` printed `warning: directory does not exist.` (even though `optipng.exe` and `duckdb.exe` opened `/tmp/al_test_785/work/...` successfully).

### Live-Verified End-to-End (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `live_com_leaked=0`)

1. **`luau-lang/luau` `0.751` (MIT, C++ MSVC VM, native x64 JIT, compiler, AST, and analyzer):**
   - Import coverage: `luau.exe` `189/189` (`hle=7`, `host=182`, `stub=0`, `unresolved=0`); `luau-analyze.exe` `236/236` (`hle=7`, `host=229`, `stub=0`, `unresolved=0`); `luau-compile.exe` `136/136` (`hle=7`, `host=129`, `stub=0`, `unresolved=0`); `luau-ast.exe` `126/126` (`hle=7`, `host=119`, `stub=0`, `unresolved=0`).
   - `luau.exe test.luau` (interpreter): printed `LUAU_OK fib(20)=6765 sum=100` (`hle_calls=362`, `wall=366.42ms`).
   - `luau.exe --codegen test.luau` (native JIT): printed `LUAU_OK fib(20)=6765 sum=100` (`hle_calls=1035`, `wall=210.20ms`).
   - `luau.exe nocall.luau` (coroutines, `buffer`, `bit32`, `os.date`, `os.clock`): printed `LUAU_NOPCALL_OK coro=154 buf=0xDEADBEEF bxor=0xF0F0 date=2023-11-14 acc=1250025000 clock_ms=0.16` (`hle_calls=410`, `wall=134.56ms`).
   - `luau-analyze.exe test.luau`: passed cleanly (`exit_code=0`, `hle_calls=58349`, `wall=443.91ms`).
   - `luau-analyze.exe bad.luau`: reported `/tmp/al_test_785/work/bad.luau(2,19): TypeError: Expected this to be 'number', but got 'string'` (`exit_code=1`, expected).
   - `luau-compile.exe --text test.luau`: emitted Luau bytecode disassembly (`hle_calls=457`, `wall=138.25ms`).
   - `luau-ast.exe test.luau`: emitted full JSON AST (`hle_calls=248`, `wall=109.85ms`).

2. **`OptiPNG` `7.9.1` (Zlib, C MinGW-w64 PNG optimizer: `optipng.exe`):**
   - Import coverage: `89/89` (`hle=10`, `host=79`, `stub=0`, `unresolved=0`).
   - `optipng.exe -o2 -out out.png test.png`: optimized `128x128` RGB PNG from `49,348` B to `261` B (`99.47%` decrease, `hle_calls=555`, `wall=190.35ms`).
   - `optipng.exe -o4 -strip all -out out4.png test.png`: optimized to identical `261` B PNG (`hle_calls=945`, `wall=172.09ms`).
   - `optipng.exe -o2 -preserve inplace.png`: in-place optimization to identical `261` B PNG (`hle_calls=554`, `wall=124.31ms`).
   - `optipng.exe -o3 -i1 -strip all -out rgba_out.png rgba.png`: optimized `64x64` RGBA interlaced PNG with `tEXt` chunk stripping from `5,474` B to `235` B (`95.71%` decrease, `hle_calls=622`, `wall=145.21ms`).
   - Python decoder verified `out.png`, `out4.png`, and `inplace.png` match input `test.png` pixels identically (`pixels_match=True`).

3. **`mikefarah/yq` `v4.55.1` (MIT, Go Windows x64: `yq_windows_amd64.exe`):**
   - Import coverage: `48/48` (`hle=10`, `host=38`, `stub=0`, `unresolved=0`).
   - `yq_windows_amd64.exe eval .project sample.yaml`: printed `AnotherLayer` (`hle_calls=553`, `dyn_load=9`, `dyn_proc=26`, `wall=301.75ms`).
   - `yq_windows_amd64.exe eval -o=json . sample.yaml`: emitted full JSON representation of `sample.yaml` (`hle_calls=595`, `dyn_load=9`, `dyn_proc=27`, `wall=311.57ms`).

4. **`jedisct1/minisign` `2.0.1` (ISC, C post-quantum SLH-DSA signature tool: `minisign.exe`):**
   - Import coverage: `132/132` (`hle=7`, `host=124`, `stub=1`, `unresolved=0`).
   - `minisign.exe -G -W -p mini.pub -s mini.key` and second key generation `mini2.pub` / `mini2.key`: generated two distinct public keys (`U0y3kDKa+f3B0TQI+lDij9U+CHxzu29JWYecw8PPfE/cgVHmKaAeH/Uh` vs `U0xIGRjs2uspFh3prYqxv0hoHOxSK/UBWcZONRURgvjn5lzd6lhMgjPf`, `hle_calls=43`, `wall=203.83ms` / `157.27ms`).
   - `minisign.exe -S -W -s mini.key -m msg.txt -x msg.txt.minisig`: signed payload (`hle_calls=33`, `wall=302.56ms`).
   - `minisign.exe -V -p mini.pub -m msg.txt -x msg.txt.minisig`: printed `Signature and comment signature verified` (`hle_calls=24`, `wall=136.70ms`).
   - Tamper test (`tampered.txt`): printed `Signature verification failed` (`exit_code=1`, expected).

5. **Bonus Verified Suites:**
   - **`FiloSottile/age` `v1.4.0` (BSD-3-Clause, Go post-quantum `age1pq1...`):** `age.exe` imports `48/48` (`unresolved=0`). The companion `age` key-generation CLI (`hle_calls=340`, `wall=217.49ms`) plus `age.exe` encrypt (`hle_calls=390`, `wall=156.86ms`) and decrypt (`hle_calls=460`, `wall=182.26ms`) round-tripped `msg.txt` byte-for-byte (`AGE_ROUNDTRIP_OK`).
   - **`jqlang/jq` `jq-1.8.2` (MIT, C):** imports `214/214` (`unresolved=0`). `--version` printed `jq-1.8.2` (`hle_calls=63`, `wall=151.34ms`); `-c .scores data.json` printed `[10,20,30,40]` (`hle_calls=14190`, `wall=274.24ms`).
   - **`meta/zstd` `v1.6.0` (BSD-3-Clause, C):** imports `113/113` (`unresolved=0`). `-f -19` (`hle_calls=55`, `wall=141.49ms`) and `-f -d` (`hle_calls=156`, `wall=137.81ms`) round-tripped `test.png` byte-for-byte (`ZSTD_ROUNDTRIP_OK`).
   - **`duckdb/duckdb` `v2.0.1` (MIT, C++ MSVC, `62.9` MB, `178,523` functions, `12,256,305` decoded insns):** imports `190/190` (`hle=31`, `host=157`, `stub=2`, `unresolved=0`). SQL aggregation returned `42 | 5050` (`hle_calls=681323`, `wall=6451.35ms`); CSV table create, `COPY TO`, and `read_csv` returned `4 | 10` (`hle_calls=716703`, `wall=5366.30ms`).
   - **`protocolbuffers/protobuf` `v37.1` (BSD-3-Clause, C++ MinGW, `13.7` MB, `13,269` functions):** imports `211/211` (`hle=18`, `host=191`, `stub=2`, `unresolved=0`). `--version` printed `libprotoc 37.1` (`hle_calls=3245`, `wall=266.24ms`); `-I. --cpp_out=pb person.proto` generated `person.pb.h` (`17,933` B) and `person.pb.cc` (`19,228` B) (`hle_calls=32051`, `wall=1237.70ms`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch17.rs` (new):**
   - Added shared pure helper `unwrap_extended_local_path(raw_path: &str) -> Result<&str, i32>` with zero allocations.
   - Wired empty `classify_export` / `lookup_export` (zero duplicate export names).
   - Added 4 unit tests covering no-duplicate export behavior, valid local/POSIX extended-length prefix acceptance, strict rejection of empty/NUL/UNC/`\??\`/`..` paths, and an end-to-end `VfsRouter` integration test exercising `cli_batch2_ext::resolve_host_path`, `cli_batch3_ext::hle_crt_waccess`, `crt_gdi_ext::hle_crt_wstat64`, `ucrt_cli_ext::hle_crt_stat64`, `cli_batch8_ext::hle_crt_wopen`, and `godot_msvcrt_gdi_final::hle_crt_remove`.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:** Registered `pub mod human_cpp_batch17;` and wired `classify_export` / `lookup_export` (+3 lines).
3. **`crates/al-hle/src/win64_os_ext/cli_batch2_ext.rs`:** Replaced duplicated prefix-unwrapping logic in `resolve_host_path` with `human_cpp_batch17::unwrap_extended_local_path`.
4. **`crates/al-hle/src/win64_os_ext/crt_gdi_ext.rs`:** Switched `resolve_guest_to_host` to `human_cpp_batch17::unwrap_extended_local_path` (mapping `ENOENT` to `EINVAL` to preserve existing contract).
5. **`crates/al-hle/src/win64_os_ext/godot_msvcrt_gdi_final.rs`:** Switched `resolve_guest_to_host` to `human_cpp_batch17::unwrap_extended_local_path` (mapping `ENOENT` to `EINVAL`).
6. **`crates/al-hle/src/win64_os_ext/ucrt_cli_ext.rs`:** Updated `hle_crt_stat64` to validate/unwrap paths via `human_cpp_batch17::unwrap_extended_local_path` before normalization.
7. **`crates/al-hle/src/win64_os_ext/cli_batch8_ext.rs`:** Updated `hle_crt_wopen` to validate/unwrap paths via `human_cpp_batch17::unwrap_extended_local_path` before calling hooks or `VfsRouter::resolve_guest_path`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloaded archives, extracted binaries, and test outputs stayed strictly in `/tmp/al_test_785/` (never committed).

| File | Bytes | SHA-256 | Source / License |
| :--- | ---: | :--- | :--- |
| `luau-windows.zip` | 3,282,967 | `07381c4c45006cbf4e26082729163ad89a7dea41430430c5dbb1322ab99e1752` | `luau-lang/luau` `0.751` (MIT) |
| `optipng-7.9.1-win64.zip` | 173,437 | `cdc632c21e11b2e0ba6f87a0df632f810827267f263b655002a849d3f87b06b2` | `OptiPNG` `7.9.1` (Zlib) |
| `minisign-2.0.1-win64.zip` | 393,349 | `c96dba875b7b8ad9c0e5f1341182ee1854f03f8b0315dfd7faa39a9770297bf9` | `jedisct1/minisign` `2.0.1` (ISC) |
| `yq_windows_amd64.exe` | 16,006,656 | `a9d709afb70d6ac5dc1a4e710560158c856b62041ca2759aa7fdb2b1f8929878` | `mikefarah/yq` `v4.55.1` (MIT) |
| `age-v1.4.0-windows-amd64.zip` | 20,272,849 | `127128b0b996b289f83515cf623665c720260cbfbb3546fbf5954e5f50b7b45f` | `FiloSottile/age` `v1.4.0` (BSD-3-Clause) |
| `jq.exe` | 1,035,264 | `a6fc67fedaf9128a3309a1e2ebb8b986aeccf70122ee46d2cb4849e423f0c627` | `jqlang/jq` `jq-1.8.2` (MIT) |
| `zstd.zip` | 1,560,495 | `d1b4337932739f4dca65c9e98517d1dc6724d6f378dfff2ebb0ead81b9e6d4f2` | `meta/zstd` `v1.6.0` (BSD-3-Clause) |
| `duckdb.zip` | 19,890,817 | `9df372514a06e9edbdca294cc43fdfbfc4e80799c8292d0964239cfcbb8718cf` | `duckdb/duckdb` `v2.0.1` (MIT) |
| `protoc.zip` | 3,697,139 | `45c8ba4bd45cee831504da9a1bd410e5c50e3a48bf658553de5586071e7640c0` | `protocolbuffers/protobuf` `v37.1` (BSD-3-Clause) |

### Key Extracted Binaries and Verified Outputs

- `luau.exe` (`1,763,840` B): `74500071f0c2f02e199fefc4b48472bb7e83b9fe7d9b7059dff68b2098559189`
- `luau-analyze.exe` (`3,817,984` B): `16e1205eeee6a96305c98edddaa01bc25a32bef22649ba50f527b574a3cbcc9e`
- `luau-compile.exe` (`1,438,208` B): `3cee501c9ce6f2f08253194de624521d42e14545a2dee9aac51eac05527a7da7`
- `luau-ast.exe` (`571,392` B): `8563b44df69733ba1008a64009afccf2450a485fe725bcad920722a72ab11994`
- `optipng.exe` (`275,456` B): `de908e5ba742c4132f7628087ca40fe8588a681c9992ae136e1ceee83dcd8139`
- `minisign.exe` (`775,680` B): `6a77aa1044fcb96f507263baeca5e895193e41608de759ef8e8f7e6d210bf438`
- `age.exe` (`7,209,984` B): `9524968f96e3295ff5366c722aa60270e6833f3e4f6886660558fba34fc377a7`
- `age` key-generation CLI (`4,366,336` B): `79a2c0a7be8146525a883ce1e2614289f158bc33607e4d5d7f9b4cad6056ef43`
- `zstd.exe` (`1,548,299` B): `9bcb7c177aeac2cac5855683281af2dad59485bb45a43bea1e7716684ae2b408`
- `duckdb.exe` (`62,862,632` B): `b2b1e558a07c2a5978d01b52b1738b1573019b79b701e497a1a11631324cd924`
- `protoc.exe` (`13,741,614` B): `cbc01dc80d1e9435b2f1e9e4faafa89c1b001807b46eae5f3ebe0e876f7ef344`
- `work/test.png` (`49,348` B): `b522a47689a36a88ceaba969d7033115404e78d91f4323c6b92e3fca66558006`
- `work/out.png`, `work/out4.png`, `work/inplace.png` (`261` B each): `a7f4b5c8cdfb0469b022f71ac5c69b41c3c1c3c096b867a7a403a3b4c31e9cf7`
- `work/rgba.png` (`5,474` B): `cbeb5a324fd6606072164b94c8394a78f9ebaf9dcbad5fa4575a732d8f75a2d9`
- `work/rgba_out.png` (`235` B): `edbd4ae03f48dbb63c634a88aaee6adef0e11d78d84a361c6ba546dbfe4e1eef`
- `work/mini.pub` (`114` B): `26e11aee8ca9357fe50cd0118fdb0707bfce0d12664d29cd8d7d5d372846b96d`
- `work/mini2.pub` (`114` B): `0a35aba16b7e864411e2214210e264b414d3a3c15bc4f7611817f6a978f5106e`
- `work/msg.txt` and `work/msg.dec` (`48` B each): `0450fce11a0afeae0954452eb517e64872205fc9f58eff5806cdd9ce5f7031a4`
- `work/duck_out.csv` (`37` B): `a9b22bbbffc3c09912b40c055f7c78f94bf001a3fe29c732894df4807a930ce1`
- `work/pb/person.pb.h` (`17,933` B): `67e5a3fa403b741717ba5925898a5a046520752e2b7d71f15df1cb43d8123ee3`
- `work/pb/person.pb.cc` (`19,228` B): `4699d17555aeb298b8d89a19d786f255472f9391193565afbceed97d1160295c`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch17 -- --test-threads=1`: passed (`4 passed; 0 failed; 0 ignored; 0.15s`).
  - `cargo test -p al-hle -j 2 --lib extended_length_prefix_resolves_while_unc_and_traversal_stay_rejected -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib crt_stdio_fopen_s_fseek_ftell_fgets_feof_ferror_wstat64_and_cwd -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.01s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch17 -- --test-threads=1`: passed (`4 passed; 0 failed; 0 ignored; 0.09s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.06s`).
