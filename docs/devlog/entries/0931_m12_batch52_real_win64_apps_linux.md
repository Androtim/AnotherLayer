# Entry #931: M12 Batch 52 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry931-m12-batch52`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **9 new documented Win64 OS/OpenMP exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch52.rs` (zero duplicates with earlier batches, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `vcomp140.dll` and `pdh.dll`) and fixes one Microsoft x64 ABI virtual-base constructor defect in `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs` (`hle_ostream_ctor` now honors the 4th `r9d` most-derived flag and writes `OSTREAM_VBTABLE` at `[this + 0]` before initializing `basic_ios<char>`).

It live-verifies **6 strictly permissive (Apache-2.0)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-51, unpacked strictly inside `/tmp/al_batch52/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning Google's C++ SentencePiece subword tokenizer suite (all 6 `.exe` binaries), Grafana Alloy (425 MB Go + CGO/PDH OpenTelemetry collector distribution), SPIFFE/SPIRE server and agent, Dapr CLI, OpenZiti `zrok2`, and OpenZiti `ziti`. Every completed run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `google/sentencepiece` `v0.2.3` (`Apache-2.0`, Google C++ MSVC subword tokenizer suite; 6 `.exe` targets):
   - **Unlocked `spm_train.exe` from 3 unresolved `VCOMP140.DLL` imports to `248/248` (`unresolved=0`)** by implementing `_vcomp_master_begin`, `_vcomp_master_end`, and `omp_get_dynamic`.
   - **Fixed a real `EXCEPTION_ACCESS_VIOLATION` (`read at 0x4`) across `spm_train.exe`, `spm_encode.exe`, `spm_decode.exe`, and `spm_export_vocab.exe`** by honoring the Microsoft x64 ABI virtual-base `r9d` flag in `msvcp140_ext::hle_ostream_ctor` (`??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z`).
   - `spm_normalize.exe --normalization_rule_name=nfkc --input=norm.txt`: **real NFKC UTF-8 normalization**, converting fullwidth `ABC` and non-breaking space input into `ABC hello` (`228/228`, `unresolved=0`, `1,064` relocs, `2` TLS callbacks, `2,598` SEH entries, `255` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `55.02ms`). Also normalized all 100 lines of a synthetic corpus cleanly.
   - `spm_train.exe --help`: printed full trainer usage manual (`248/248`, `unresolved=0`, `1,498` relocs, `3,461` SEH entries, `4,840` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `85.86ms`).
   - `spm_encode.exe --help`: printed full encoder usage manual (`226/226`, `unresolved=0`, `1,102` relocs, `2,585` SEH entries, `1,027` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `57.70ms`).
   - `spm_decode.exe --help`: printed full decoder usage manual (`225/225`, `unresolved=0`, `1,006` relocs, `2,470` SEH entries, `764` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `59.77ms`).
   - `spm_eval.exe --help`: printed full evaluator usage manual (`225/225`, `unresolved=0`, `944` relocs, `2,427` SEH entries, `471` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `51.12ms`).
   - `spm_export_vocab.exe --help`: printed full vocabulary exporter manual (`226/226`, `unresolved=0`, `958` relocs, `2,442` SEH entries, `665` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `53.23ms`).
2. `grafana/alloy` `v1.23.0` (`Apache-2.0`, Go + OpenTelemetry Collector Contrib distribution, `425,468,632` B):
   - **Unlocked startup panic** `Failed to find PdhValidatePathW procedure in pdh.dll` (inside `opentelemetry-collector-contrib/pkg/winperfcounters/internal/third_party/telegraf/win_perf_counters`) by implementing the 6 missing `pdh.dll` exports.
   - `alloy-windows-amd64.exe --version`: printed `alloy, version v1.23.0 (branch: HEAD, revision: 79c9f9a)` / `go1.27.5` / `windows/amd64` (`168/168`, `unresolved=0`, `1,912,462` relocs, `2` TLS callbacks, `337,833` SEH entries, `8,597` HLE calls, `dyn_load=29`, `dyn_proc=90`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `3,854.18ms`).
   - `alloy-windows-amd64.exe --help`: printed full subcommand reference (`8,662` HLE calls, `dyn_load=29`, `dyn_proc=90`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `3,726.17ms`).
3. `spiffe/spire` `v1.17.0` (`Apache-2.0`, Go SPIFFE identity server and agent; 2 `.exe` targets):
   - `spire-server.exe --version`: printed `1.17.0` (`145/145`, `unresolved=0`, `803,552` relocs, `169,615` SEH entries, `2,226` HLE calls, `dyn_load=17`, `dyn_proc=43`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,784.83ms`).
   - `spire-server.exe --help`: printed full command reference (`2,192` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,767.43ms`).
   - `spire-agent.exe --version`: printed `1.17.0` (`50/50`, `unresolved=0`, `339,216` relocs, `79,885` SEH entries, `2,059` HLE calls, `dyn_load=16`, `dyn_proc=38`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `787.81ms`).
   - `spire-agent.exe --help`: printed full command reference (`2,699` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `814.25ms`).
4. `dapr/cli` `v1.19.1` (`Apache-2.0`, Go Dapr microservice CLI):
   - `dapr.exe --version`: printed `CLI version: 1.19.1` / `Runtime version: n/a` (`50/50`, `unresolved=0`, `394,450` relocs, `105,232` SEH entries, `2,189` HLE calls, `dyn_load=16`, `dyn_proc=56`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,083.62ms`).
   - `dapr.exe --help`: printed full command reference (`2,418` HLE calls, `dyn_load=16`, `dyn_proc=45`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,069.61ms`).
5. `openziti/zrok` `v2.0.13` (`Apache-2.0`, Go zero-trust sharing CLI):
   - `zrok2.exe version`: printed ASCII banner and `v2.0.13 [6ded1ad9]` (`147/147`, `unresolved=0`, `464,824` relocs, `2` TLS callbacks, `90,019` SEH entries, `2,300` HLE calls, `dyn_load=21`, `dyn_proc=63`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `997.09ms`).
   - `zrok2.exe --help`: printed full command reference (`2,835` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `962.12ms`).
6. `openziti/ziti` `v2.0.9` (`Apache-2.0`, Go OpenZiti networking CLI):
   - `ziti.exe version`: printed `v2.0.9` (`50/50`, `unresolved=0`, `403,192` relocs, `76,879` SEH entries, `2,738` HLE calls, `dyn_load=20`, `dyn_proc=50`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `814.18ms`).
   - `ziti.exe --help`: printed full command reference (`2,734` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `768.71ms`).
   - **Real PKI CA generation:** `ziti.exe pki create ca --pki-root /tmp/al_batch52/ziti_pki --ca-file test-ca --ca-name TestCA` printed `Success` (`6,648` HLE calls, `dyn_load=20`, `dyn_proc=52`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,698.15ms`, sandboxed with zero host leaks).

### Skipped Archives During Intake

- `ArthurSonzogni/FTXUI` `v7.0.3` (`MIT`, `ftxui-7.0.3-win64.zip`, `11,173,976` B, SHA-256 `2b58569657c0f8d9fad87ea82f0b06447cd368d3407f60f8c12f1ced0cccea7d`): skipped during intake because the release archive contains only static libraries and headers (`0` `.exe`, `0` `.dll`).
- `oneclick/rubyinstaller2` `RubyInstaller-4.1.0-1` (`BSD-3-Clause`, `rubyinstaller-4.1.0-1-x64.7z`, `20,155,464` B, SHA-256 `dca0bfe073ac61a40d53db6a4ef00b6b452149bbd915e87b3e5f842cd43d6953`): `ruby.exe` (`32,256` B) imports `x64-ucrt-ruby410.dll` (`7,459,328` B), which in turn imports `bin/ruby_builtin_dlls/libgmp-10.dll` (`670,620` B, GNU GMP). Because the loader did not search `bin/ruby_builtin_dlls/` and GNU GMP carries a copyleft license (`LGPL-3.0/GPL-2.0`), this suite was left unverified and deleted with `/tmp/al_batch52/`.
- `netbirdio/netbird` `v0.86.1`: skipped before downloading because the repository license reported `NOASSERTION` in GitHub metadata (likely dual-licensed).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch52.rs`)

Implemented **9 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`vcomp140.dll` (3):**
  - `_vcomp_master_begin` (returns `1` on the master thread in AnotherLayer's single-threaded OpenMP team model, matching `human_cpp_batch24::_vcomp_single_begin`).
  - `_vcomp_master_end` (paired exit no-op).
  - `omp_get_dynamic` (returns `0`, indicating dynamic thread adjustment is disabled).
- **`pdh.dll` (6):**
  - `PdhValidatePathW` (validates UTF-16 counter path syntax: returns `PDH_INVALID_ARGUMENT` for null/empty/whitespace, `PDH_CSTATUS_BAD_COUNTERNAME` if missing or trailing backslash, `ERROR_SUCCESS` otherwise).
  - `PdhCollectQueryDataWithTime` (writes current UTC Windows FILETIME in 100-ns ticks since 1601-01-01).
  - `PdhGetCounterTimeBase` (writes `10_000_000` 100-ns ticks per second).
  - `PdhGetCounterInfoW` (returns `PDH_MORE_DATA` with exact 112-byte `PDH_COUNTER_INFO_W` Win64 struct size when buffer is too small, otherwise fills `dwLength`, `dwType`, `CVersion`, `CStatus`, and points all string pointers safely to an empty UTF-16 NUL inside `DataBuffer`).
  - `PdhGetRawCounterValue` (fills 40-byte Win64 `PDH_RAW_COUNTER` with `PERF_COUNTER_RAWCOUNT`, current FILETIME, and `MultiCount=1`).
  - `PdhGetRawCounterArrayW` (returns zero-item sandboxed instance array cleanly).

### Runtime Fix (`crates/al-hle/src/win64_os_ext/msvcp140_ext.rs`)

- Updated `hle_ostream_ctor` (`??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z`) to accept the hidden 4th Microsoft x64 ABI parameter `init_vbtable: i32` (`r9d`). When `r9d != 0` (most-derived `std::basic_ostream<char>`), it now stores `OSTREAM_VBTABLE.as_ptr()` (`[0, 0x10]`) at `[this + 0]` before calling `init_msvc_stream_vbase(this, sb)`. Added a unit-test assertion covering `init_vbtable = 1`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`google/sentencepiece` `v0.2.3` `spm_train.exe` real corpus training:** After resolving `VCOMP140.DLL` and fixing `hle_ostream_ctor`, `spm_train.exe` cleanly loads all 64 sentences (`Loaded all 64 sentences`, calling `snextc` 3,776 times and `sbumpc` 64 times across the 3,840-byte file), spawns 2 worker threads (`CreateThread=2`, `SleepConditionVariableSRW=5`, `WakeAllConditionVariable=8`, `_Thrd_join=2`), and then reports `all chars count=0` after `Normalizing sentences...` (`trainer_interface.cc:575`, `hle_errors=0`, `88.75ms`). Investigating the `ThreadPool` / condition-variable handoff or `basic_istream` line buffer population between worker threads should unlock full on-Linux SentencePiece training, encoding, decoding, and vocab export.
2. **`oneclick/rubyinstaller2` `RubyInstaller-4.1.0-1` DLL subdirectory search:** `ruby.exe` uses a sibling `bin/ruby_builtin_dlls/` folder for `libgmp-10.dll` and `libwinpthread-1.dll`, which is outside the flat directory search used for external PE64 binaries.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch52/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `sentencepiece-0.2.3-Windows-x64.7z` | 5,512,821 | `1373e5073835f6b94d41c084ba09347417caadeb54f12a4c91e50cab588ff2af` | Apache-2.0 |
| `alloy-windows-amd64.exe.zip` | 110,485,073 | `2d0b751b2dfbab8ad69559490865bdebb80ab87b93a3a4a4ed48ff51b6b072d3` | Apache-2.0 |
| `spire-1.17.0-windows-amd64.zip` | 73,588,422 | `ec75f75b04b2658de44c3c18c36ba3d053a15be53248cfdd933b2d216b2799b4` | Apache-2.0 |
| `dapr_windows_amd64.zip` | 57,080,675 | `fd9c01b339802e361f21deafef91c08d39fa883b3de4d04ef69116b84cb3f1d9` | Apache-2.0 |
| `zrok_2.0.13_windows_amd64.tar.gz` | 36,242,997 | `971f64a1d55f99a18883a53f0c98ae071993739efdeca4b22d8548b1542d7a6d` | Apache-2.0 |
| `ziti-windows-amd64-2.0.9.zip` | 47,170,619 | `670ae3d6a9975b9e107271bd65b14d3c9ec9abdf32ae4c33fabc6efcb57a20ea` | Apache-2.0 |
| `ftxui-7.0.3-win64.zip` (skipped: libs only) | 11,173,976 | `2b58569657c0f8d9fad87ea82f0b06447cd368d3407f60f8c12f1ced0cccea7d` | MIT |
| `rubyinstaller-4.1.0-1-x64.7z` (skipped: GMP subdir) | 20,155,464 | `dca0bfe073ac61a40d53db6a4ef00b6b452149bbd915e87b3e5f842cd43d6953` | BSD-3-Clause (bundles GMP) |

### Extracted Key PE64 Binaries

- `sentencepiece/bin/spm_encode.exe` (`860,160` B): `60b6b9fbc4628f65f1c6268c769fd11a3786d5651691d7e8a4cf49ed70f4a77a`
- `sentencepiece/bin/spm_decode.exe` (`828,416` B): `f64c5a9db2e7bd42a54a9b578842ac037fba35a8da944cf1242d5d0830266306`
- `sentencepiece/bin/spm_eval.exe` (`820,736` B): `e85b545ba003e936b8f327d066eb06731fed838afcd4c5e0be0668af0a504289`
- `sentencepiece/bin/spm_export_vocab.exe` (`820,736` B): `2d77a7fc75015cc40582a95533814a5226baaace0e4efa0bd7cd00e8cfb600e3`
- `sentencepiece/bin/spm_normalize.exe` (`1,859,072` B): `fcc7a1ccc64f6f8b6cef9f1090afdeb9e9a55bfa4b681292dd2dc7fc759512a3`
- `sentencepiece/bin/spm_train.exe` (`2,179,584` B): `b73a0c1582c935d521489376bd6c71c14e939c0743fd822e20eab099ccf0226e`
- `alloy/alloy-windows-amd64.exe` (`425,468,632` B): `cb1daeee6eb7a8da9d54e1c4dcbe7b34a7095cecc8bc377174685016cd573516`
- `spire/bin/spire-server.exe` (`188,000,768` B): `d0cfddff1d5b2fb47b0b5b1f0ffb13cb075b6a00d1d4a782d26e91641085a5f4`
- `spire/bin/spire-agent.exe` (`81,096,192` B): `2563f442786845ee5cf4324ab37d3a88683b4f9bf52ca7f753b7157fde1d7e97`
- `dapr/dapr.exe` (`147,252,736` B): `b8a35c39c5573d63ee0f50a32291cf2fd376ec4eeca810b31983377695b1602e`
- `zrok/zrok2.exe` (`106,284,544` B): `8fe26e5ed8f25a39ad4207881719859de6174809619e8e74fcd43565b922e6ee`
- `ziti/ziti.exe` (`114,264,576` B): `423f14521bd0ad32aad502789de4d277f59d336351f523f4897695b1d9be1af8`
- `ruby/bin/ruby.exe` (`32,256` B, skipped): `ef5701815669de1df0d97f74210f6a1ae95c19089f6f432b2c2f50741c1b4c92`
- `ruby/bin/x64-ucrt-ruby410.dll` (`7,459,328` B, skipped): `aeb4f9d1e991e4b9d9433e30f16fde2f6b0210fb87f24d339a9935146b3ba86e`
- `ruby/bin/ruby_builtin_dlls/libgmp-10.dll` (`670,620` B, skipped): `657e6dabb425b8a745a4b820c8408c7bc1ef0fc0251b3271d6927c9c36e27897`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`FMT_PASS`, `0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`CLIPPY_PASS`, `0` warnings; `55.10s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch52`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle --lib -j 3 -- msvcp140_ext`: passed (`8 passed; 0 failed; 0 ignored; 0.02s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`13.72s` incremental after `msvcp140_ext::hle_ostream_ctor` fix).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2257` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch52` removed inside WSL and verified absent (`CLEANUP_OK`).
