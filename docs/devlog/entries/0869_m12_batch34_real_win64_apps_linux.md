# Entry #869: M12 Batch 34 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry869-m12-batch34-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **31 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch34.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`, including a new `"directml.dll"` arm), unlocking 100% Linux HLE import coverage for three major applications across AI/ONNX, C++ ncnn/Vulkan image upscaling, and GraalVM native compilation:

- `google/magika` `cli/v1.1.0` (`Apache-2.0`, Google AI file-type detector with ONNX Runtime): **unlocked `514/521` -> `521/521` (`unresolved=0`)**, executed **5,459,840 HLE calls** (`hle_errors=0`, `exit_code=0`), and ran real neural-network classification on CPU fallback (`sample.py` -> `python` `0.8250`, `sample.json` -> `json` `0.8060`, `sample.rs` -> `rust` `0.5560`).
- `nihui/waifu2x-ncnn-vulkan` `20250915` (`MIT`, C++ ncnn/Vulkan image upscaler): **unlocked `116/117` -> `117/117` (`unresolved=0`)** via OpenMP `_vcomp_for_static_init`.
- `apple/pkl` `0.33.2` (`Apache-2.0`, `94.1 MB` GraalVM native image): **unlocked `369/392` -> `392/392` (`unresolved=0`)**, advancing into runtime execution (`42` HLE calls, `hle_errors=0`) before exiting `127`.

It live-verifies **15 strictly permissive (MIT / Apache-2.0 / BSD-2-Clause / ISC)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-33, unpacked strictly inside `/tmp/m12_batch34/` in WSL and removed completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), covering OCaml, C++, Go, MinGW-GNU/AVX2, ONNX Runtime, libcurl/libxml2, and Rust toolchains. Every live run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `google/magika` `cli/v1.1.0` (`Apache-2.0`, Rust + C++ ONNX Runtime AI file-type detector, `24.4 MB`): **unlocked `514/521` -> `521/521`**, real neural-network file classification (`exit_code=0`)
2. `meta/flow` (`facebook/flow`) `v0.354.0` (`MIT`, OCaml JS static type checker, `138.5 MB`, `387,587` SEH entries): `--version` and real `ast --tokens` JS/Flow parsing (`exit_code=0`)
3. `nihui/waifu2x-ncnn-vulkan` `20250915` (`MIT`, C++ ncnn/Vulkan image upscaler, `5.1 MB`): **unlocked `116/117` -> `117/117`**, printed full CLI usage (`unresolved=0`)
4. `xiph/rav1e` `v0.8.1` (`BSD-2-Clause`, Rust/ASM AVX2 AV1 video encoder `rav1e.dll`, `29.2 MB`): `167/167` imports (`unresolved=0`), `exit_code=0 (EntryReturn)`
5. `microsoft/go-sqlcmd` `v1.11.0` (`MIT`, Go SQL Server CLI, `25.2 MB`): `--version` and `--help` (`exit_code=0`)
6. `peak/s5cmd` `v2.3.0` (`MIT`, Go S3 CLI, `18.2 MB`): `version` and `--help` (`exit_code=0`)
7. `DNSCrypt/dnscrypt-proxy` `2.1.22` (`ISC`, Go encrypted DNS proxy, `12.8 MB`): `-version` and `-help` (`exit_code=0`)
8. `Orange-OpenSource/hurl` `8.1.0` (`Apache-2.0`, Rust + side-by-side `libcurl.dll`/`libxml2.dll`): `hurl.exe --version` (`exit_code=0`) and real `hurlfmt.exe --out json sample.hurl` + `--check` (`exit_code=0`)
9. `tamasfe/taplo` `0.10.0` (`MIT`, Rust TOML toolkit, `13.7 MB`): real in-place `taplo.exe fmt sample.toml` formatting (`exit_code=0`)
10. `crate-ci/typos` `v1.54.0` (`Apache-2.0`, Rust spell checker, `10.8 MB`): real spell check catching `"teh"` -> `["the"]` and `"recieve"` -> `["receive"]` (`exit_code=2` as documented) and clean exit `0` on `sample.rs`
11. `lycheeverse/lychee` `lychee-v0.25.0` (`Apache-2.0`, Rust link checker, `19.5 MB`): real offline HTML link check (`successful=1` for `about.html`, `errors=1` for `file:///D:/missing.html`, `exit_code=2` as documented)
12. `extrawurst/gitui` `v0.28.1` (`MIT`, Rust git TUI, `9.9 MB`): `--version` and `--help` (`exit_code=0`)
13. `hatoo/oha` `v1.17.0` (`MIT`, Rust PGO HTTP load tester, `7.0 MB`): `--version` and `--help` (`exit_code=0`)
14. `sxyazi/yazi` `v26.9.1` (`MIT`, Rust terminal file manager, `33.0 MB` `yazi.exe` + `11.6 MB` `ya.exe`): `yazi.exe --version`, `ya.exe --version`, and `ya.exe --help` (`exit_code=0`)
15. `ekzhang/bore` `v0.6.0` (`MIT`, Rust TCP tunnel, `1.8 MB`): `--version` and `--help` (`exit_code=0`)

Additional binaries probed for coverage and follow-up tracking (`apple/pkl`, `fastfetch-cli/fastfetch`, `o2sh/onefetch`, `nihui/realcugan-ncnn-vulkan`, and `nihui/srmd-ncnn-vulkan`) are recorded under Follow-Up Findings.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch34.rs`)

Implemented **31 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` (plus a new `"directml.dll"` arm) in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`vcomp140.dll` (1 export, unlocks `waifu2x-ncnn-vulkan.exe` `116/117` -> `117/117`):**
  - `_vcomp_for_static_init`: 32-bit OpenMP static loop initializer matching the single-threaded team model in `human_cpp_batch6::hle_vcomp_for_static_init_i8`.
- **`directml.dll` (1 export, unblocks `magika.exe` DirectML fallback):**
  - `DMLCreateDevice1` (also matched via ordinal `#2`): clears `*ppv` and returns `E_NOTIMPL` so ONNX Runtime / Magika falls back cleanly to CPU inference.
- **`msvcp140.dll` (6 exports, unlocks `magika.exe` `514/521` -> `521/521`):**
  - `?fill@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBA_WXZ`
  - `?tie@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBAPEAV?$basic_ostream@_WU?$char_traits@_W@std@@@2@XZ`
  - `?gbump@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXH@Z`
  - `?pbase@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`
  - `?setp@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W0@Z`
  - `?setp@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W00@Z`
- **`advapi32.dll` (8 exports, unblocks `apple/pkl`):**
  - `AddAccessAllowedAceEx`, `AddAccessDeniedAceEx`: full ACL/SID header validation and ACE append matching Windows SDK binary layout (`ERROR_INSUFFICIENT_BUFFER` on overflow, `ERROR_INVALID_PARAMETER` on malformed ACL/SID).
  - `CryptEncrypt`, `CryptGenKey`, `CryptGetKeyParam`, `CryptSetKeyParam`, `CryptSignHashA`, `CryptVerifySignatureA`: sandboxed legacy CryptoAPI validation returning `NTE_BAD_KEY` / `ERROR_INVALID_HANDLE` / `NTE_BAD_SIGNATURE` / `NTE_NOT_SUPPORTED` without touching host keystores.
- **`ucrtbase.dll` / `msvcrt.dll` (2 exports, unblocks `apple/pkl`):**
  - `_wcsupr`: in-place UTF-16 uppercase conversion handling ASCII and single-codepoint Unicode mappings.
  - `wcsncat`: bounded wide-character append capped at `MAX_WIDE_SCAN`.
- **`crypt32.dll` (1 export, unblocks `apple/pkl`):**
  - `CertGetPublicKeyLength`: reads `CERT_PUBLIC_KEY_INFO.PublicKey` bit-blob fields (`cbData * 8 - cUnusedBits`).
- **`iphlpapi.dll` (4 exports, unblocks `apple/pkl`):**
  - `ConvertInterfaceNameToLuidW`: resolves `"loopback"` / `"lo"` / `"loopback_0"` to `IF_TYPE_SOFTWARE_LOOPBACK` (`24 << 48`) and returns `ERROR_NOT_FOUND` otherwise.
  - `GetAnycastIpAddressTable`: offline sandbox clears `*Table` and returns `ERROR_NO_DATA`.
  - `IcmpSendEcho2Ex`: offline sandbox rejects outbound ICMP (`ERROR_INVALID_HANDLE` / `ERROR_NOT_SUPPORTED`).
  - `NotifyAddrChange`: clears `*Handle` and returns `ERROR_IO_PENDING` (overlapped) or `ERROR_NOT_SUPPORTED`.
- **`kernel32.dll` / `kernelbase.dll` (1 export, unblocks `apple/pkl`):**
  - `GetGeoInfoA`: returns standard US defaults for `GEO_NATION`, `GEO_ISO2`/`GEO_NAME`, `GEO_ISO3`, `GEO_ISO_UN_NUMBER`, and `GEO_FRIENDLYNAME`/`GEO_OFFICIALNAME`, honoring size queries (`cchData == 0`) and `ERROR_INSUFFICIENT_BUFFER`.
- **`mswsock.dll` (1 export, unblocks `apple/pkl`):**
  - `TransmitFile`: offline sandbox returns `0` with `WSAENOTCONN`.
- **`ncrypt.dll` (4 exports, unblocks `apple/pkl`):**
  - `NCryptDecrypt`, `NCryptEncrypt`, `NCryptTranslateHandle`, `NCryptVerifySignature`: parameter validation with `NTE_INVALID_PARAMETER`, `NTE_BAD_SIGNATURE`, or `NTE_NOT_SUPPORTED`.
- **`user32.dll` (1 export, unblocks `apple/pkl`):**
  - `GetUserObjectInformationA`: supports `UOI_FLAGS` (`12`-byte zeroed struct), `UOI_NAME` (`"Default"`), and `UOI_TYPE` (`"Desktop"`).
- **`vcruntime140.dll` (1 export, unlocks `apple/pkl` `369/392` -> `392/392`):**
  - `_local_unwind`: conservative SEH unwind helper.

## Live-Verified Batch 34 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `google/magika` `cli/v1.1.0` (Apache-2.0, AI/ONNX Runtime file detector)
- **Unlocked by Batch 34:** Linux HLE import coverage moved from `514/521` (`7` unresolved across `DirectML.dll!#2` and 6 `MSVCP140.dll` wide `basic_ios`/`basic_streambuf` exports) to `521/521` (`unresolved=0`).
- `magika.exe --version`: printed `magika 1.1.0 standard_v3_3` (`exit_code=0`, `161,070` relocs, `36,271` SEH entries, `hle_calls=2,027`, `wall=319.66ms`).
- `magika.exe --help`: printed full CLI usage (`exit_code=0`, `hle_calls=2,768`, `wall=327.79ms`).
- **Functional AI/ONNX neural-network inference:** `magika.exe --json sample.py sample.json sample.rs` executed **5,459,840 HLE calls** (`hle_errors=0`, `wall=15,057.25ms`, `exit_code=0`, `crt_exit`) and accurately classified all three files on CPU fallback:
  - `sample.py` -> `label=python`, `mime=text/x-python`, `score=0.8250`
  - `sample.json` -> `label=json`, `mime=application/json`, `score=0.8060`
  - `sample.rs` -> `label=rust`, `mime=application/x-rust`, `score=0.5560`

### 2. `meta/flow` (`facebook/flow`) `v0.354.0` (MIT, OCaml JS static type checker)
- `flow.exe --version`: printed `Flow, a static type checker for JavaScript, version 0.354.0` (`exit_code=0`, `215/215` imports, `43,396` relocs, `387,587` SEH entries).
- **Functional OCaml JS/Flow parsing:** `flow.exe ast --tokens` parsed typed Flow JavaScript from stdin and emitted the full JSON AST (`exit_code=0`, `hle_calls=512`, `wall=1,996.27ms`).

### 3. `nihui/waifu2x-ncnn-vulkan` `20250915` (MIT, C++ ncnn/Vulkan image upscaler)
- **Unlocked by Batch 34:** import coverage moved from `116/117` (`1` unresolved: `VCOMP140.DLL!_vcomp_for_static_init`) to `117/117` (`unresolved=0`).
- `waifu2x-ncnn-vulkan.exe -h`: printed full CLI usage (`hle_calls=1,395`, `hle_errors=0`, `wall=104.55ms`; upstream returns `-1` / `4294967295` on `-h`).

### 4. `xiph/rav1e` `v0.8.1` (BSD-2-Clause, Rust/ASM AVX2 AV1 video encoder DLL)
- `rav1e.dll` (`29.2 MB`): `167/167` imports (`unresolved=0`), `exit_code=0 (EntryReturn)`, `7,158` relocs, `4,443` SEH entries, `hle_calls=2`, `wall=89.39ms`.

### 5. `microsoft/go-sqlcmd` `v1.11.0` (MIT, Go SQL Server CLI)
- `sqlcmd.exe --version`: printed `Version: v1.11.0` (`exit_code=0`, `48/48` imports, `104,656` relocs, `19,927` SEH entries).
- `sqlcmd.exe --help`: printed full command list (`exit_code=0`, `hle_calls=1,282`, `wall=246.10ms`).

### 6. `peak/s5cmd` `v2.3.0` (MIT, Go S3 CLI)
- `s5cmd.exe version`: printed `v2.3.0-991c9fb` (`exit_code=0`, `47/47` imports, `63,034` relocs).
- `s5cmd.exe --help`: printed full command list (`exit_code=0`, `hle_calls=880`, `wall=169.26ms`).

### 7. `DNSCrypt/dnscrypt-proxy` `2.1.22` (ISC, Go encrypted DNS proxy)
- `dnscrypt-proxy.exe -version`: printed `2.1.22` (`exit_code=0`, `48/48` imports, `55,814` relocs).
- `dnscrypt-proxy.exe -help`: printed full CLI flags (`exit_code=0`, `hle_calls=419`, `wall=149.48ms`).

### 8. `Orange-OpenSource/hurl` `8.1.0` (Apache-2.0, Rust + side-by-side `libcurl.dll`/`libxml2.dll`)
- `hurl.exe --version`: printed `hurl 8.1.0 (Windows) libcurl/8.23.0 Schannel zlib/1.3.2 nghttp2/1.70.0` (`exit_code=0`, `crt_exit`, `13,578` relocs).
- `hurlfmt.exe --version`: printed `hurlfmt 8.1.0` (`exit_code=0`).
- **Functional Hurl conversion:** `hurlfmt.exe --out json sample.hurl` emitted structured JSON for the HTTP request and `jsonpath` assert (`exit_code=0`, `hle_calls=3,337`, `wall=90.38ms`), and `hurlfmt.exe --check sample.hurl` passed (`exit_code=0`, `hle_calls=2,212`, `wall=95.37ms`).

### 9. `tamasfe/taplo` `0.10.0` (MIT, Rust TOML toolkit)
- `taplo.exe --version`: printed `taplo 0.10.0` (`exit_code=0`, `148/148` imports, `31,910` relocs).
- **Functional in-place TOML formatting:** `taplo.exe fmt sample.toml` formatted `name='demo'` -> `name = 'demo'` and `foo =  {  path = "./foo"  }` -> `foo = { path = "./foo" }` (`exit_code=0`, `hle_calls=6,577`, `wall=254.96ms`, output `74` B, SHA-256 `040b4e61fc1c642fbead83db894efbe4d075d658d7d8440a95ecb8e2db9946bf`).

### 10. `crate-ci/typos` `v1.54.0` (Apache-2.0, Rust spell checker)
- `typos.exe --version`: printed `typos-cli 1.54.0` (`exit_code=0`, `122/122` imports, `282,116` relocs).
- **Functional spell checking:** `typos.exe --format json typos.txt` detected both `"teh"` -> `["the"]` and `"recieve"` -> `["receive"]` (`exit_code=2` as documented when typos exist, `hle_calls=274,622`, `wall=866.02ms`), and `typos.exe sample.rs` exited `0` with zero false positives (`hle_calls=274,544`, `wall=843.76ms`).

### 11. `lycheeverse/lychee` `lychee-v0.25.0` (Apache-2.0, Rust link checker)
- `lychee.exe --version`: printed `lychee 0.25.0` (`exit_code=0`, `241/241` imports, `54,464` relocs, `47,201` SEH entries).
- **Functional offline HTML link checking:** `lychee.exe --offline --no-progress --format json index.html` verified both links (`successful=1` for `about.html`, `errors=1` for `file:///D:/missing.html`, `exit_code=2` as documented for broken links, `hle_calls=10,462`, `wall=329.38ms`).

### 12. `extrawurst/gitui` `v0.28.1` (MIT, Rust git TUI)
- `gitui.exe --version`: printed `gitui 0.28.1` (`exit_code=0`, `362/362` imports, `22,334` relocs).
- `gitui.exe --help`: printed full CLI options (`exit_code=0`, `hle_calls=1,252`, `wall=148.26ms`).

### 13. `hatoo/oha` `v1.17.0` (MIT, Rust PGO HTTP load tester)
- `oha-windows-amd64-pgo.exe --version`: printed `oha 1.17.0` (`exit_code=0`, `252/252` imports, `16,306` relocs).
- `oha-windows-amd64-pgo.exe --help`: printed full CLI options (`exit_code=0`, `hle_calls=6,067`, `wall=135.39ms`).

### 14. `sxyazi/yazi` `v26.9.1` (MIT, Rust terminal file manager)
- `yazi.exe --version`: printed `Yazi / Version: 26.9.1 (8dd895c 2026-09-01)` (`exit_code=0`, `338/338` imports, `79,757` SEH entries).
- `ya.exe --version` and `ya.exe --help`: printed full CLI subcommands (`exit_code=0`, `271/271` imports, `hle_calls=2,445`, `wall=203.76ms`).

### 15. `ekzhang/bore` `v0.6.0` (MIT, Rust TCP tunnel)
- `bore.exe --version`: printed `bore-cli 0.6.0` (`exit_code=0`, `125/125` imports, `3,712` relocs).
- `bore.exe --help`: printed full CLI subcommands (`exit_code=0`, `hle_calls=565`, `wall=55.17ms`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`apple/pkl` `0.33.2` (`392/392` imports, `unresolved=0`):** Unlocked all 23 missing imports and ran `42` HLE calls (`hle_errors=0`, `wall=868.20ms`) before exiting `127` via `crt_exit`.
2. **`fastfetch-cli/fastfetch` `2.74.0` (`MIT`, C):** `286/330` Linux HLE imports (`44` unresolved across `ADVAPI32` Perf/WMI/LSA, `ntdll` `Nt*`/`Rtl*`, `GDI32` `D3DKMT*`, `USER32`, `WINBRAND`, and `WTSAPI32`).
3. **`nihui/realcugan-ncnn-vulkan` & `nihui/srmd-ncnn-vulkan` `20220728` (`MIT`, C++ ncnn/Vulkan):** Older 2022 builds statically import `67` `vulkan-1.dll` symbols directly (whereas `waifu2x-ncnn-vulkan` `20250915` loads Vulkan dynamically via `LoadLibrary` / `GetProcAddress`).
4. **`o2sh/onefetch` `3.6.0` (`165/165` imports, `unresolved=0`):** Exited `1` with `os error 2` awaiting `git.exe` on Windows `PATH`.
5. **`sxyazi/yazi` `yazi.exe --help`:** While `yazi.exe --version` and `ya.exe --help` exited `0`, `yazi.exe --help` exited `1` with `The handle is invalid. (os error 6)`.
6. **`meta/flow` `check-contents`:** Needs a project `.flowconfig` root in the mapped Windows drive (`D:\`), whereas `flow.exe ast --tokens` ran end-to-end from stdin with `exit_code=0`.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch34/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `fastfetch-windows-amd64.zip` | 1,535,797 | `c7f478d19d17e1116756008db3eb46bce0ca8ce2af42a5c6bc465a1843593584` | MIT |
| `waifu2x-ncnn-vulkan-20250915-windows.zip` | 35,497,352 | `7425be94b94e4c8f37a1e433ac0e0100c43790e2c37418f4b65d8235adfbdc87` | MIT |
| `realcugan-ncnn-vulkan-20220728-windows.zip` | 45,977,449 | `c6e08d46c11704b1e3a1ada9ddd591cb5005f52f132136c8633ba25def400e01` | MIT |
| `srmd-ncnn-vulkan-20220728-windows.zip` | 19,208,707 | `df491c0c85d347b1e85f20d959d92db6531ae603ce8c7e8d4cd02c643cb5116f` | MIT |
| `flow-win64-v0.354.0.zip` | 47,997,948 | `f5df0335857be919425bb3aecf514bb6d72eb155bfbea500c7c52099ce79a794` | MIT |
| `rav1e-0.8.1-windows-gnu-avx2.zip` | 20,029,738 | `1e9a24f3c719c0b3abb9944b4aff8469b806ba5411a28fdca046951d9b480fd5` | BSD-2-Clause |
| `magika-cli-x86_64-pc-windows-msvc.zip` | 10,076,032 | `d4de347c53e2d25f9663780c93fdf26d156284c64d6a5ec4bcdb829f9994f6f3` | Apache-2.0 |
| `sqlcmd-windows-amd64.zip` | 24,659,757 | `61eb3ac8953ee3d9fffdfa9e554642a404822dacbb9195e46fd683e3910b5558` | MIT |
| `s5cmd_2.3.0_Windows-64bit.zip` | 5,220,988 | `9d8a98c1d9f6284c6d54aeec3daeb5f1412fd101850ae756c1e70dd8ffe52166` | MIT |
| `dnscrypt-proxy-win64-2.1.22.zip` | 5,080,109 | `6b2146a4e0311c3772147a88d47fc5c0e9d029d497cc551c15a0f1547c013878` | ISC |
| `pkl-windows-amd64.exe` | 94,146,560 | `42c85c346980a2646cedf14aea76c58a612432efdf371851eb9379ab06683779` | Apache-2.0 |
| `hurl-8.1.0-x86_64-pc-windows-msvc.zip` | 5,039,487 | `dd4eb70d966f37f872d5df9be3926ea18d97e9a93f216cd0875bf0db447d7798` | Apache-2.0 |
| `taplo-windows-x86_64.zip` | 5,182,591 | `1615eed140039bd58e7089109883b1c434de5d6de8f64a993e6e8c80ca57bdf9` | MIT |
| `typos-v1.54.0-x86_64-pc-windows-msvc.zip` | 3,247,198 | `37c04ce3b64345871fe12f13702cb060db609b6d7b9aa7ce617630da293a5dea` | Apache-2.0 |
| `gitui-win.tar.gz` | 4,757,777 | `fab116ccdf9ae4e17378db912d76cc26e60aefd2226f44e665120dea166867e4` | MIT |
| `onefetch-win.tar.gz` | 6,155,223 | `7e5fc61893c2376f07ead9e69270162302cb60829d06985f93e148641c357e58` | MIT |
| `oha-windows-amd64-pgo.exe` | 7,042,048 | `2855a2449e11a6f064dd0a6b3bd271100d5c85e63d55c2fb672a91f7c5e17209` | MIT |
| `lychee-x86_64-pc-windows-msvc.zip` | 7,095,911 | `2fb4987acfcd1c29a94bc094ef778614fc794707a839ceb519a842388e548b6e` | Apache-2.0 |
| `yazi-x86_64-pc-windows-msvc.zip` | 17,126,329 | `7c033e5f2de6355fd03d865319053fc97db780275974ed17653c057f5d0f8d21` | MIT |
| `bore-v0.6.0-x86_64-pc-windows-msvc.zip` | 673,531 | `01709c64fe2787cdc9a21d7030b0f08ad72dff0c36b7ecb72f4f667a55a34b4f` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/magika/magika.exe` (`24,358,400` B): `3631dab2f57ec42b6646ce141397671132707cd7e7633f4511fe47171efe69eb`
- `bin/flow/flow/flow.exe` (`138,516,992` B): `54cf83243c665f61b8f3825a5e0ee011c8ccae2b098b57a604e0f68a6b4e4b2c`
- `bin/waifu2x/waifu2x-ncnn-vulkan-20250915-windows/waifu2x-ncnn-vulkan.exe` (`5,094,912` B): `7ef2efc4c54e1a963046b3a9b0aee6bca5b1487a7c907373035a10f4187a733d`
- `bin/pkl/pkl-windows-amd64.exe` (`94,146,560` B): `42c85c346980a2646cedf14aea76c58a612432efdf371851eb9379ab06683779`
- `bin/rav1e/rav1e-windows-gnu-sdk/bin/rav1e.dll` (`29,198,545` B): `4ef1728cdf96ccaab222fe80cd545dabcb3a6c7d09dbdb2c0c7688f8eaa2d822`
- `bin/sqlcmd/sqlcmd.exe` (`25,167,160` B): `16ae4745768b07de77cde859c4ae4fa131021bc7e2b22b795f77e9f50d1b5914`
- `bin/s5cmd/s5cmd.exe` (`18,185,728` B): `e2356c742c74cce5c6b6100162d0071a3f71e2fed2ed895c2011061a95b3299a`
- `bin/dnscrypt/win64/dnscrypt-proxy.exe` (`12,835,328` B): `54e137c63cc2d16ea11587f0bfabe301dc6ac5eace2d5031f6bafaf2b0ca131e`
- `bin/hurl/hurl.exe` (`4,807,168` B): `3cddd64d05e0ca36b51bf5e9ac4b2468b4d823db3241f2b897b937f36992027c`
- `bin/hurl/hurlfmt.exe` (`2,177,536` B): `ee2f3db47f126ad7d2b567684be03fac781804ad76ddc501e27b059e497fdc8f`
- `bin/taplo/taplo.exe` (`13,706,752` B): `12660d24becf05a78b39133112e91d1bd319b22b8e49660448c222a6858a6827`
- `bin/typos/typos.exe` (`10,827,776` B): `f153a2e4efa4bd816cfe6c12ded7a35712850c92f7b15f08a51ecc35332c1c0a`
- `bin/gitui/gitui.exe` (`9,923,584` B): `a164ce2b7cd3d8f173623c76ae7746b64c0af5dc27215ed8eccc829ff6735638`
- `bin/onefetch/onefetch.exe` (`12,971,008` B): `619cb07199e1678b5c3697f295149096f4dbd5c8b4e721260e3e8746bc2e1714`
- `bin/oha/oha-windows-amd64-pgo.exe` (`7,042,048` B): `2855a2449e11a6f064dd0a6b3bd271100d5c85e63d55c2fb672a91f7c5e17209`
- `bin/lychee/lychee-x86_64-pc-windows-msvc/lychee.exe` (`19,518,976` B): `7df858fb992fc995432e2cf2164867d74da3ec0484cc4104e48f2b239ea958a0`
- `bin/yazi/yazi-x86_64-pc-windows-msvc/yazi.exe` (`33,046,528` B): `314b30de6f68a783d1e89cdfa72b808495288a9a6f67085f5fe88c02c03044c8`
- `bin/yazi/yazi-x86_64-pc-windows-msvc/ya.exe` (`11,561,984` B): `512ccfed7a956dc979e90a317590df150b7a021bf125778f566332d7343f4d88`
- `bin/bore/bore.exe` (`1,782,784` B): `e8c1096ea01460ba9dbf30017b5eccf2100f63ef2c701930e56fcaca239b48cc`
- `bin/fastfetch/fastfetch.exe` (`2,266,928` B): `3b8fed23f4469bb956c5bf6aefcd86adb2f59b561ccb83eeda625741edee3abe`
- `work/sample.toml` (`74` B): `040b4e61fc1c642fbead83db894efbe4d075d658d7d8440a95ecb8e2db9946bf`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `48.53s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch34`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 10s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch34`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-869`: `PASS` (`2008` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-869`: `PASS` (`48` progress/trace files validated).
