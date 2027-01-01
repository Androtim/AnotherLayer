# Entry #940: M12 Batch 55 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry940-m12-batch55`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **4 new documented Win64 OS/CRT/MSVC exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch55.rs` (zero duplicates with earlier batches, wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs` under `ncrypt.dll`, `msvcp140.dll`, and `ucrtbase.dll` / `msvcrt.dll`), shares the existing `NEW_HANDLER` atomic slot in `human_cpp_batch36.rs`, adds `_calloc_base` next to `calloc` in `crates/al-runtime/src/linux64_exec/symbol_table.rs` and `crates/al-runtime/src/external_exec.rs` (plus `_free_base` and `_malloc_base` in `external_exec.rs` so `--inspect-only` matches `symbol_table.rs`), and introduces a **general OS-private UCRT forwarder rule** (`ucrtbase.dll` / `msvcrt.dll` `_o_<sym>` -> `<sym>`) in both `symbol_table.rs` and `external_exec.rs`.

That single general `_o_*` rule plus 2 `ncrypt.dll` exports unlocked **Microsoft's `symcryptunittest.exe` (`v103.13.0`, `MIT`) from 61 unresolved imports straight to `174/174` (`unresolved=0`)**, running **7 live cryptographic test suites** (SHA-256, AES, ChaCha20, Poly1305, HMAC-SHA256, SHA-3, and HKDF) and over **508 million multi-threaded crypto checks** end-to-end on Linux with `exit_code=0 (crt_exit)`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

It live-verifies **10 strictly permissive (`MIT` / `Apache-2.0`)** official, unmodified Windows x64 open-source releases (11 archives, zero overlap with Batches 1-54, unpacked strictly inside `/tmp/al_batch55/` in WSL and deleted completely after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. `microsoft/SymCrypt` `v103.13.0` (`MIT`, Microsoft C/C++ cryptographic library and unit test suite: `symcryptunittest.exe`, `symcrypt.dll`, `symcrypttestmodule.dll`):
   - **Unlocked `symcryptunittest.exe`** from `61` unresolved imports (`59` `api-ms-win-crt-private-l1-1-0.dll!_o_*` forwarders plus `ncrypt.dll!NCryptSecretAgreement` and `ncrypt.dll!NCryptDeriveKey`) to **`174/174` (`unresolved=0`)**. Companion DLLs `symcrypt.dll` (`41/41`) and `symcrypttestmodule.dll` (`48/48`) also resolved at `100.0%`.
   - Detected host CPU features (`GenuineIntel`, `Fam = 0x06`, `Model = 0xb7`, `sse2,ssse3,aesni,pclmulqdq,rdrand,rdseed,avx2,savexmmnofail,shani,adx,bmi2,vaes,cmpxchg16b`) and completed 24 FIPS self-tests on every suite run (`TestSaveXmmEnabled`).
   - `+symcrypt +Sha256 noperftests`: `Sha256: 100,312` verified results, multi-thread test `69,914,048` tests run (`976,180` HLE calls, `1,097,857` `api-ms-win-crt-private-l1-1-0.dll` calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `8790.64ms`).
   - `+symcrypt +Aes noperftests`: `AesCbc: 19,062`, `AesCcm: 7,495`, `AesCfb: 20,854`, `AesCmac: 30,027`, `AesCtrDrbg: 94`, `AesCtrF142: 45`, `AesEcb: 26,659`, `AesGcm: 75,197`, `AesKw: 6,216`, `AesKwp: 6,144`, multi-thread test `73,674,240` tests run (`2,665,673` HLE calls, `3,080,463` `api-ms-win-crt-private-l1-1-0.dll` calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `14138.39ms`).
   - `+symcrypt +ChaCha20 noperftests`: `ChaCha20: 30,219`, `ChaCha20Poly1305: 5,002`, multi-thread test `76,402,624` tests run (`527,691` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `7392.55ms`).
   - `+symcrypt +Poly1305 noperftests`: `Poly1305: 10,067`, multi-thread test `70,145,856` tests run (`253,906` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `6782.98ms`).
   - `+symcrypt +HmacSha256 noperftests`: `HmacSha256: 100,153`, multi-thread test `70,811,904` tests run (`975,012` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `8530.90ms`).
   - `+symcrypt +Sha3 noperftests`: `Sha3-224: 100,299`, `Sha3-256: 100,283`, `Sha3-384: 100,219`, `Sha3-512: 100,155`, `Sha384: 100,440`, multi-thread test `74,769,216` tests run (`4,189,107` HLE calls, `4,455,458` `api-ms-win-crt-private-l1-1-0.dll` calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `20003.20ms`).
   - `+symcrypt +Hkdf noperftests`: `HkdfHmacSha1: 4`, `HkdfHmacSha256: 3`, multi-thread test `73,864,832` tests run (`172,874` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `6378.18ms`).
2. `uxlfoundation/oneTBB` `v2023.3.0` + `tcm-1.7.0` (`Apache-2.0`, C++ MSVC threading runtime and allocator DLLs):
   - **Resolved `MSVCP140.dll!?get_new_handler@std@@YAP6AXXZXZ` in `tbbmalloc_proxy.dll`**, moving coverage from `70/79` (1 missing MSVC export + 8 sibling `tbbmalloc.dll` exports) to `71/79` (zero missing OS/CRT/MSVC exports; only the 8 sibling `tbbmalloc.dll` exports remain).
   - Static audit confirmed `tbb12.dll` (`127/127`, `100.0%`), `tbbbind.dll` (`105/105`, `100.0%`), and `tbbmalloc.dll` (`68/68`, `100.0%`) resolve completely; `tcm.dll` (`75/104`), `tbbbind_2_0.dll` (`49/71`), and `tbbbind_2_5.dll` (`49/76`) have zero missing OS/CRT/MSVC exports (all remaining entries belong to the optional external `libhwloc-15.dll`).
3. `moby/buildkit` `v0.35.2` (`Apache-2.0`, Go):
   - `buildctl.exe --version`: printed `buildctl github.com/moby/buildkit v0.35.2 44bd8481ac316b532d5514834d7796cfcd1f4ec6` (`50/50`, `unresolved=0`, `111,122` relocs, `23,783` SEH entries, `677` HLE calls, `dyn_load=8`, `dyn_proc=19`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `240.05ms`).
   - `buildctl.exe --help`: printed full command listing (`819` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `211.44ms`).
   - `buildkitd.exe --version`: printed `buildkitd github.com/moby/buildkit v0.35.2 44bd8481ac316b532d5514834d7796cfcd1f4ec6` (`50/50`, `unresolved=0`, `260,894` relocs, `48,284` SEH entries, `1,269` HLE calls, `dyn_load=9`, `dyn_proc=25`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `468.60ms`).
4. `ossf/scorecard` `v5.7.0` (`Apache-2.0`, Go `go1.27.4`):
   - `scorecard.exe version`: printed OpenSSF Scorecard banner and `GitVersion: v5.7.0` (`48/48`, `unresolved=0`, `467,870` relocs, `75,252` SEH entries, `2,014` HLE calls, `dyn_load=18`, `dyn_proc=45`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `641.02ms`).
5. `knative/client` `knative-v1.24.1` (`Apache-2.0`, Go):
   - `kn-windows-amd64.exe version`: printed `Version: v1.24.1`, `knative-serving v1.24.0`, and `knative-eventing v1.24.0` (`50/50`, `unresolved=0`, `219,704` relocs, `64,317` SEH entries, `1,763` HLE calls, `dyn_load=8`, `dyn_proc=30`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `637.33ms`).
6. `ory/kratos` `v26.2.0` (`Apache-2.0`, Go + CGO SQLite):
   - `kratos.exe version`: printed `Version: v26.2.0` (`160/160`, `unresolved=0`, `304,902` relocs, `50,304` SEH entries, `1,984` HLE calls, `dyn_load=11`, `dyn_proc=36`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `455.57ms`).
   - `kratos.exe migrate status --help`: printed migration help (`2,015` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `514.96ms`).
7. `ory/hydra` `v26.2.0` (`Apache-2.0`, Go + CGO SQLite):
   - `hydra.exe version`: printed `Version: v26.2.0` (`160/160`, `unresolved=0`, `188,166` relocs, `43,395` SEH entries, `1,830` HLE calls, `dyn_load=11`, `dyn_proc=35`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `373.80ms`).
   - `hydra.exe migrate status --help`: printed migration status help (`2,071` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `424.57ms`).
8. `GoogleCloudPlatform/docker-credential-gcr` `v2.2.4` (`Apache-2.0`, Go):
   - `docker-credential-gcr.exe version`: printed `Google Container Registry Docker credential helper 2.2.4` (`48/48`, `unresolved=0`, `42,120` relocs, `7,494` SEH entries, `268` HLE calls, `dyn_load=7`, `dyn_proc=13`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `92.73ms`).
9. `openfga/cli` `v0.9.0` (`Apache-2.0`, Go):
   - `fga.exe version`: printed `fga version v0.9.0` (`48/48`, `unresolved=0`, `172,822` relocs, `32,399` SEH entries, `2,074` HLE calls, `dyn_load=13`, `dyn_proc=37`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `297.89ms`).
   - **Real OpenFGA DSL transform:** `fga.exe model transform --file /tmp/al_batch55/model.fga` parsed schema 1.1 model syntax (`user` and `document` types with `reader`, `writer`, and `viewer: reader or writer`) and emitted valid JSON (`1,914` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `392.60ms`).
10. `in-toto/witness` `v0.12.0` (`Apache-2.0`, Go):
    - `witness.exe version`: printed `witness v0.12.0-afeb5a1` (`50/50`, `unresolved=0`, `269,842` relocs, `65,252` SEH entries, `1,308` HLE calls, `dyn_load=12`, `dyn_proc=35`, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `586.99ms`).
    - `witness.exe verify --help`: printed verification policy flags (`1,484` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `694.87ms`).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch55.rs`)

Implemented **4 unique documented exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/process escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ncrypt.dll` (2 exports):** `NCryptSecretAgreement` and `NCryptDeriveKey` (validate non-null handles and output pointers, clear outputs cleanly, return documented CNG status codes `NTE_BAD_KEY` / `NTE_INVALID_PARAMETER` / `NTE_NOT_SUPPORTED`).
- **`msvcp140.dll` (1 export):** `?get_new_handler@std@@YAP6AXXZXZ` (reads the shared `NEW_HANDLER` atomic slot maintained by `human_cpp_batch36::hle_std_set_new_handler` via a `pub(crate) fn current_new_handler()` helper, eliminating duplicated state).
- **`ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-locale-l1-1-0.dll`, 1 export):** `_wsetlocale` (bounded UTF-16LE locale query returning static `"C\0"` for NULL/empty/`C`/`POSIX`/`C.UTF-8`/`.UTF-8`/`en_US.UTF-8`/`en-US` and `NULL` otherwise).

## General Runtime Changes (`al-runtime`)

- **`crates/al-runtime/src/linux64_exec/symbol_table.rs` & `crates/al-runtime/src/external_exec.rs`:**
  - Added general `_o_<symbol>` -> `<symbol>` forwarding for `ucrtbase.dll` / `msvcrt.dll` (with `!base.is_empty() && !base.starts_with("_o_")` recursion guard), matching how Windows `api-ms-win-crt-private-l1-1-0.dll` forwards all OS-private CRT entrypoints to their standard UCRT counterparts.
  - Added `"_calloc_base"` next to `"calloc"` in `symbol_table.rs` and `external_exec.rs` (sharing the exact same `hle_crt_calloc` allocator as `_malloc_base` and `_free_base`), and listed `"_free_base"` / `"_malloc_base"` in `external_exec.rs::is_linux_hle_supported_symbol` so `--inspect-only` accurately reports `174/174 (unresolved=0)` for `symcryptunittest.exe`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **Occasional `kratos.exe version` startup timeout:** On the first sweep, `kratos.exe version` hit a 30s timeout once; immediately afterward, both `kratos.exe version` (`455.57ms`) and `kratos.exe migrate status --help` (`514.96ms`) completed cleanly with `exit_code=0` and `hle_errors=0`. Checking Go runtime thread/futex scheduling under parallel load is worth keeping in mind if reproduced.
2. **Optional `libhwloc-15.dll` for `oneTBB` / `tcm`:** `tbb12.dll`, `tbbbind.dll`, and `tbbmalloc.dll` are already at `100.0%` coverage; `tcm.dll` (`29` symbols), `tbbbind_2_0.dll` (`22` symbols), and `tbbbind_2_5.dll` (`27` symbols) only miss external `libhwloc-15.dll` topology symbols (which upstream ships separately).
3. **`leanprover/lean4` `v4.37.1` archive format:** `lean-4.37.1-windows.tar.zst` (`688,151,277` B, `Apache-2.0`) was skipped in this batch because neither `zstd` nor Python `zstandard` is installed in the WSL environment.

## Official Archives, Binaries, and Verified Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch55/` in WSL and were deleted completely after verification (`CLEANUP_OK: True`, never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `symcrypt-windows-amd64-release-103.13.0-286762b7.zip` | 18,257,896 | `90ea7631331d23a43e0abc7f7af89b44bda67cfa183a70a8b76d988d9d3036b8` | MIT |
| `oneapi-tbb-2023.3.0-win.zip` | 21,705,732 | `32e7058375b7aaec78c4720d161a707e29148545137c9b1972602690bbc3d4d2` | Apache-2.0 |
| `tcm-1.7.0-win.zip` | 462,825 | `cb33122273e60a6c9a6b4f871d4b5e1d11971d571ff272473fb6e9a3a171a6ed` | Apache-2.0 |
| `buildkit-v0.35.2.windows-amd64.tar.gz` | 54,069,976 | `49116ac40b82c0c0b994f3381c3a363a0636be18dd0fe4434ed3baf1f6e694e0` | Apache-2.0 |
| `scorecard_5.7.0_windows_amd64.tar.gz` | 29,007,450 | `f050ec52248c434764e4f2228cba150151568b8bcc1c2b095d027afe0c32bea2` | Apache-2.0 |
| `kn-windows-amd64.exe` | 84,757,504 | `a3146e4112ecffc908c641c9fc5b2199eaceaa2cfc571e9032a7a7270e57769c` | Apache-2.0 |
| `kratos_26.2.0-windows_sqlite_64bit.zip` | 19,946,695 | `44f24d6294578b346620edae0f263accd76510293ef374f3b8deb102b363f97d` | Apache-2.0 |
| `hydra_26.2.0-windows_sqlite_64bit.zip` | 16,371,737 | `f76a5e605551a2c89c24ffc189b9f2faba0c1288632d086366e137084f75b815` | Apache-2.0 |
| `docker-credential-gcr_windows_amd64-2.2.4.tar.gz` | 3,769,118 | `5d06c864f579c72cce0c7f905978df22a00ca7f15c94d346ea6af727d9be9f1f` | Apache-2.0 |
| `fga_0.9.0_windows_amd64.tar.gz` | 12,456,788 | `730a6e3aa1999fbd1d58aa5a59bfa9332285c6c597231c6cd8963c4c45f9be2c` | Apache-2.0 |
| `witness_0.12.0_windows_amd64.tar.gz` | 24,130,962 | `a962e9e72a380cd842f67f196518cc318fc70f13f3cd3442bfb9bead387e7ce3` | Apache-2.0 |

### Extracted Key PE64 Binaries

- `symcrypt/test/symcryptunittest.exe` (`17,405,752` B): `0c77ecfacf0bffbaa931b9a3ff4e48859b67ecedeea0c9fb62cfd964c7140ecc`
- `symcrypt/dll/symcrypt.dll` (`502,048` B): `55532eb177f309cc68e23e44b58b68f86e0b06cd72405cdb497b53bba09a222a`
- `symcrypt/test/symcrypttestmodule.dll` (`528,696` B): `675bfe2360b5f91e639986b86a891a9c5915ca0e69c5d3e314b9da76a5c68b21`
- `onetbb/oneapi-tbb-2023.3.0/redist/intel64/vc14/tbb12.dll` (`357,024` B): `cce36547c4e61f5cf0dd27b0439d137c304158167b56008fd51404a4f381662c`
- `onetbb/oneapi-tbb-2023.3.0/redist/intel64/vc14/tbbbind.dll` (`300,192` B): `dae8282006b85ec4606d128c020bae0db220a574253ee5405d7682901a884f8b`
- `onetbb/oneapi-tbb-2023.3.0/redist/intel64/vc14/tbbbind_2_0.dll` (`51,872` B): `a139d8b164905553e72baeab43bc2f166bb776f7c029ae27b66b48b9fb084b26`
- `onetbb/oneapi-tbb-2023.3.0/redist/intel64/vc14/tbbbind_2_5.dll` (`53,408` B): `e63400ca5cf079a3da522b4d576267eafe3d7f61aae47b34c5dcac3775c48dee`
- `onetbb/oneapi-tbb-2023.3.0/redist/intel64/vc14/tbbmalloc.dll` (`140,448` B): `1bab79be3a49d35fdb19c00b2ed5e6afba192a64aaa04651f208291d15f4ef8f`
- `onetbb/oneapi-tbb-2023.3.0/redist/intel64/vc14/tbbmalloc_proxy.dll` (`86,176` B): `c84b61b2fca19a0d93bcfd45e45428012e365b88777497827c99dcc1d24158d5`
- `tcm/tcm-1.7.0/bin/tcm.dll` (`223,392` B): `02ae2c9087047b4bfc4b81018b7c4cb21b23d658e68e35cc12d217070adfd2f1`
- `buildkit/bin/buildctl.exe` (`35,738,112` B): `7a08512660d1956ddd4e438213fbd40120d38afd7b21f6346e4e9e1ac8017374`
- `buildkit/bin/buildkitd.exe` (`78,585,856` B): `90ec06fee7417d3729d04462d9cef9c4dbb2e5447cff9b617d31114491160722`
- `scorecard/scorecard.exe` (`85,149,184` B): `e7373c59662395a2390f0934cb351bd9b29b04bb7901fd74b8aca1311d28cdf6`
- `kn/kn-windows-amd64.exe` (`84,757,504` B): `a3146e4112ecffc908c641c9fc5b2199eaceaa2cfc571e9032a7a7270e57769c`
- `kratos/kratos.exe` (`57,632,768` B): `a3a85138349940d49b2334540069c98a1cfb02cd99aa576d6bd678b686cdaf29`
- `hydra/hydra.exe` (`44,902,400` B): `570d7199741c716c286ca43869f3b88a48a59b9393a34bc3cd54736a6a51a76a`
- `gcr/docker-credential-gcr.exe` (`9,128,960` B): `5dabdaaa0f3d0aabd2da679244519fd0cfaacdaa3b20161410db771aa669c638`
- `fga/fga.exe` (`35,401,728` B): `3b1afae6e16fe3cb4e1ea4f818adce0d63e44bdbe13bf315c02e74e64102349c`
- `witness/witness.exe` (`75,069,952` B): `af9e288041852c5ddb7d4565ea975d393bc693b63b4f95b2cc83590885285807`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `56.46s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch55`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`3.66s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2302` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch55` removed inside WSL and verified absent (`CLEANUP_OK: True`).
