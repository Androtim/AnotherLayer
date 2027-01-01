# Entry #922: M12 Batch 49 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry922-m12-batch49`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **5 new documented Win64 OS exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch49.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`). Three of those entries cleanly reuse existing verified sandboxed implementations (`advapi32.dll!OpenSCManagerA` delegates to `cli_batch15_ext::hle_open_sc_manager_w`, `advapi32.dll!ChangeServiceConfig2A` widens `SERVICE_DESCRIPTIONA` and delegates to `cli_batch16_ext::hle_change_service_config2_w`, and `user32.dll!DialogBoxIndirectParamA` delegates directly to `godot_user32_final_a_m.dialog_box_indirect_param_w`).

It live-verifies **8 strictly permissive (BSD-2-Clause / MIT / Apache-2.0)** official, unmodified Windows x64 open-source releases (**14 PE64 `.exe` targets tested**, zero overlap with Batches 1-48, unpacked strictly inside `/tmp/al_batch49/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C (Win32), C++ (MSVC, GCC, and LLVM 23.1.3), and Go utilities. Every run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `ponylang/ponyc` `0.78.2` (`BSD-2-Clause`, C/C++ MSVC + LLVM 23.1.3 compiler suite; 7 `.exe` targets):
   - **Unlocked all 5 remaining executables with one missing Windows 11 Winsock2 import (`ws2_32.dll!ProcessSocketNotifications`)**: `pony-lint.exe`, `pony-doc.exe`, `pony-dep.exe`, `pony-lsp.exe`, and `pony-agent-server.exe` now resolve 100% of static imports (`unresolved=0`) and print their exact version strings with `exit_code=0`.
   - `ponyc.exe --version`: printed `0.78.2 [release]` and `Compiled with: LLVM 23.1.3 -- Clang-22.1.3-x64 1951` (`425/425`, `unresolved=0`, `165,006` relocs, `91,663` SEH entries, `230` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,618.51ms`).
   - `ponylink.exe --help`: resolved all `364/364` imports (`unresolved=0`, `62,560` relocs, `53,027` SEH entries, `218` HLE calls, `hle_errors=0`, `exit_code=1`, `crt_exit`, `946.51ms`), printed `ponylink: cannot open --help: No such file or directory`.
   - `pony-lint.exe --version`: printed `pony-lint 0.78.2` (`518/518`, `unresolved=0`, `189,530` relocs, `132,609` SEH entries, `460` HLE calls, `ws2_32.dll=2`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,615.62ms`).
   - `pony-doc.exe --version`: printed `pony-doc 0.78.2` (`519/519`, `unresolved=0`, `186,610` relocs, `132,376` SEH entries, `462` HLE calls, `ws2_32.dll=2`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,810.73ms`).
   - `pony-dep.exe --version`: printed `pony-dep 0.78.2` (`540/540`, `unresolved=0`, `198,252` relocs, `137,500` SEH entries, `2,001` HLE calls, `ws2_32.dll=2`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,756.36ms`).
   - `pony-lsp.exe --version`: printed `pony-lsp 0.78.2` (`518/518`, `unresolved=0`, `192,044` relocs, `132,857` SEH entries, `459` HLE calls, `ws2_32.dll=2`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `2,016.34ms`).
   - `pony-agent-server.exe --version`: printed `pony-agent-server 0.78.2` (`514/514`, `unresolved=0`, `188,154` relocs, `132,477` SEH entries, `462` HLE calls, `ws2_32.dll=2`, `hle_errors=0`, `exit_code=0`, `crt_exit`, `1,865.91ms`).
2. `civetweb/civetweb` `v1.16` (`MIT`, C Win32 embedded HTTP server `CivetWeb.exe`):
   - **Unlocked all 3 missing Win64 OS imports** (`ADVAPI32.dll!ChangeServiceConfig2A`, `ADVAPI32.dll!OpenSCManagerA`, and `USER32.dll!DialogBoxIndirectParamA`), moving from `358/361` to `361/361` (`unresolved=0`).
   - `CivetWeb.exe -h`: printed `CivetWeb v1.16, built on Apr 10 2023` and the full CLI server/client/htpasswd option manual (`126` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=1`, `crt_exit`, `69.11ms`).
3. `GameTechDev/PresentMon` `v2.6.1` (`MIT`, C++ MSVC Win32 / ETW telemetry tool `PresentMon-2.6.1-x64.exe`):
   - **Unlocked the single missing import (`tdh.dll!TdhLoadManifestFromBinary`)**, moving from `162/163` (`unresolved=1`) to `163/163` (`unresolved=0`).
   - `--help`: executes cleanly through `82` tracked HLE calls (`dyn_load=8`, `dyn_proc=6`, `hle_errors=0`, `wx_violations=0`, `58.99ms`), then hits MSVC delay-load exception `0xC06D007E` (noted under Follow-Up Findings).
4. `fhanau/Efficient-Compression-Tool` `v0.9.5` (`Apache-2.0`, C++ lossless optimizer `ect.exe`):
   - `ect.exe -help`: printed full usage and compression options (`206/206`, `unresolved=0`, `57` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `69.93ms`).
   - `ect.exe -9 /tmp/al_batch49/work/test_img.png`: losslessly recompressed the valid `10,362`-byte 64x64 RGB PNG down to `135` bytes (`Saved 9.99KB out of 10.12KB (98.6972%)`, verified valid PNG header magic, `5,566` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `214.21ms`, output SHA-256 `63d0f66b1196ba802c98afa2caf6d331a06772fd639b7e82363276711c14c7cb`).
   - `ect.exe -gzip /tmp/al_batch49/work/sample.txt`: compressed the `3,584`-byte text file down to `1,989` bytes (`Saved 1.56KB out of 3.50KB (44.5033%)`, verified valid GZIP header magic and exact lossless round-trip SHA-256 match, `188` HLE calls, `hle_errors=0`, `exit_code=0`, `crt_exit`, `70.44ms`, output SHA-256 `938607e34ae8d0b4fd509761b3b8c61136b7ded990de633aa89b0cd899c96579`).
5. `google/guetzli` `v1.0.1` (`Apache-2.0`, C++ perceptual JPEG encoder `guetzli_windows_x86-64.exe`):
   - No args: printed full usage manual (`79/79`, `unresolved=0`, `65` HLE calls, `hle_errors=0`, `exit_code=1`, `ExitProcess`, `39.43ms`).
   - `--quality 85 /tmp/al_batch49/work/test_img_guetzli.png /tmp/al_batch49/work/out.jpg`: encoded the real `10,362`-byte PNG into a valid `442`-byte JPEG (`\xff\xd8\xff` header verified, `43,652` HLE calls, `hle_errors=0`, `wx_violations=0`, `exit_code=0`, `ExitProcess`, `218.79ms`, output SHA-256 `72ba094e9df001ef538f1fb867721ba7127198c72311456b44b9446ed73afe39`).
6. `docker/buildx` `v0.39.1` (`Apache-2.0`, Go BuildKit CLI):
   - `version`: printed `github.com/docker/buildx v0.39.1 334b63fe2bb0f0e89a8fd067704a0d113f57ec25` (`50/50`, `unresolved=0`, `280,390` relocs, `56,388` SEH entries, `2,013` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `699.98ms`).
   - `--help`: printed full command reference (`1,490` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `584.87ms`).
7. `carapace-sh/carapace-bin` `v1.8.6` (`MIT`, Go multi-shell completion tool):
   - `--version`: printed `carapace-bin 1.8.6` (`48/48`, `unresolved=0`, `160,566` relocs, `65,911` SEH entries, `409` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,136.27ms`).
   - `--help`: printed full CLI usage manual (`459` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,200.60ms`).
8. `argoproj/argo-workflows` `v4.1.8` (`Apache-2.0`, Go workflow CLI):
   - `version --short`: printed `argo: v4.1.8` (`50/50`, `unresolved=0`, `533,000` relocs, `127,846` SEH entries, `2,100` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,288.24ms`).
   - `--help`: printed full CLI reference (`1,887` HLE calls, `hle_errors=0`, `exit_code=0`, `ExitProcess`, `1,188.71ms`).

### Skipped Archives During Intake

- `ar51an/iperf3-win-builds` `3.22.2` (`iperf-3.22.2-win64.zip`): deleted immediately during intake and excluded because it bundles GPL `cygwin1.dll` (`3,246,645` B).
- `apache/thrift` `v0.25.0` (`thrift-0.25.0-setup.exe`) and `SWI-Prolog/swipl-devel` `V11.1.3` (`swipl-11.1.3-1.x64.exe`): skipped because both are installer executables requiring `7z` (not installed in WSL or on the host path).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch49.rs`)

Implemented **5 documented Win64 exports** (pure Rust `std`, zero external crates, zero host service-control, ETW manifest, or host socket-notification escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`advapi32.dll` (2):** `OpenSCManagerA` (widens optional ANSI machine and database names to UTF-16 and delegates to `cli_batch15_ext::hle_open_sc_manager_w`) and `ChangeServiceConfig2A` (widens `SERVICE_DESCRIPTIONA` when `dwInfoLevel == SERVICE_CONFIG_DESCRIPTION` and delegates to `cli_batch16_ext::hle_change_service_config2_w`).
- **`tdh.dll` (1):** `TdhLoadManifestFromBinary` (validates a non-empty UTF-16 binary path and returns sandboxed `ERROR_FILE_NOT_FOUND` without reading host ETW manifests).
- **`user32.dll` (1):** `DialogBoxIndirectParamA` (delegates directly to `default_os_ext().godot_user32_final_a_m.dialog_box_indirect_param_w`, which shares the identical `DLGTEMPLATE` / `DLGTEMPLATEEX` binary header layout).
- **`ws2_32.dll` (1):** `ProcessSocketNotifications` (zeros `*receivedEntryCount` when valid, validates non-null `completionPort` and array pointers for non-zero counts with `ERROR_INVALID_PARAMETER`, and honestly returns `ERROR_NOT_SUPPORTED` under the sandbox).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`GameTechDev/PresentMon` `v2.6.1` MSVC delay-load exception `0xC06D007E`:** All `163/163` static and delay-load imports resolve cleanly (`unresolved=0`, including `tdh.dll!TdhLoadManifestFromBinary`), yet `PresentMon-2.6.1-x64.exe` still raises `0xC06D007E` (`ERROR_MOD_NOT_FOUND` in `__delayLoadHelper2`) after `dyn_load=8`, `dyn_proc=6`. Investigating which delay-loaded DLL name `LoadLibraryExA` rejects (or adding synthetic DLL handle resolution for `tdh.dll` in the dynamic loader) should unlock its full CLI output.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch49/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `ponyc-x86-64-pc-windows-msvc.zip` | 307,532,003 | `dc2e9726e9c012cc20cfca321d6e9d24163564088dff281f10fe9903ff8365fc` | BSD-2-Clause |
| `CivetWeb_Win64_V1.16.zip` | 952,060 | `352bb3cf8b9f6583a158ec69f7c050c355a1d7490a024efa63113aa920e56bf6` | MIT |
| `PresentMon-2.6.1-x64.exe` | 980,320 | `809c339627136cb618b1c702a330045614d90bed42a9a4c74f0d817d8142845a` | MIT |
| `ect-0.9.5-win64.zip` | 715,046 | `9218661a91fd939668e2033f77eddb7db513286e1c91e6fe62013a40c27c21ba` | Apache-2.0 |
| `guetzli_windows_x86-64.exe` | 579,072 | `bbac41d606c96cc57a94c802e581591647d6e1cfc83a97522509edbd392faeca` | Apache-2.0 |
| `buildx-v0.39.1.windows-amd64.exe` | 69,929,000 | `4a665d2c71f6f87a42313cb8847b8e834e2dfb1626a1b57fcdbaacf41a6c8387` | Apache-2.0 |
| `carapace-bin_1.8.6_windows_amd64.zip` | 20,588,033 | `80e98ae6ac9c8854f23cb6f8345ccc6a4b82730aa00aa2e60c2cfb2b5c888408` | MIT |
| `argo-windows-amd64.exe.gz` | 80,620,925 | `1efdbf9be1eb546da79606c47aeb7e5a44d2a3e904d35db9fb6df40de045aeca` | Apache-2.0 |

### Extracted Binaries and Verified Test Artifacts

- `ponyc/bin/ponyc.exe` (`110,096,384` B): `3b40b637bfc730ec379e43e279559642b2ac500ccc8820e0da73a85c7c05368b`
- `ponyc/bin/ponylink.exe` (`74,659,328` B): `df5c30ab49e8388f66faf023f52f9b6cc90698b61bfe820555dd28eb699acef9`
- `ponyc/bin/pony-lint.exe` (`126,482,432` B): `3c39950b562c81a5e6d12edc2a632a37457fb487ceaa7dae99bc372e35e99667`
- `ponyc/bin/pony-doc.exe` (`126,041,600` B): `2675be6e42ad6d0437819d0ba14013cf824711ef9cddebe66a9cf45ea0de1d1d`
- `ponyc/bin/pony-dep.exe` (`127,863,296` B): `d318d908d88cee0e9f7e8b673b9bdca0e38f9c8704c5286694bf7f65ba9c5636`
- `ponyc/bin/pony-lsp.exe` (`127,329,792` B): `96a8eee5eb59ca2d0f663ce5775eb1859199ff0f82e0a5210ef3a92aae15b262`
- `ponyc/bin/pony-agent-server.exe` (`126,169,088` B): `781bf7eab0c426a86078bace2b782bc5262dee35f858edd78a2dae7d09ea4f76`
- `civetweb/CivetWeb/CivetWeb.exe` (`1,823,232` B): `304f7bdf5807a71c72679b642bb129f1eefed2aacdfe85c00def30eaaf057371`
- `presentmon/PresentMon-2.6.1-x64.exe` (`980,320` B): `809c339627136cb618b1c702a330045614d90bed42a9a4c74f0d817d8142845a`
- `ect/ect.exe` (`2,099,200` B): `4ff4d81950f88c2cf734a5a845c00ca3c52950f68b6588a3e803a37b03ac54b2`
- `guetzli/guetzli_windows_x86-64.exe` (`579,072` B): `bbac41d606c96cc57a94c802e581591647d6e1cfc83a97522509edbd392faeca`
- `buildx/buildx-v0.39.1.windows-amd64.exe` (`69,929,000` B): `4a665d2c71f6f87a42313cb8847b8e834e2dfb1626a1b57fcdbaacf41a6c8387`
- `carapace/carapace.exe` (`108,072,960` B): `a5a9a6c75e57c143f92f30c9d3934b19d27b372a1f338895916867741aa27dec`
- `argo/argo-windows-amd64.exe` (`210,515,456` B): `d9c2792e9a1fff19091a786cec22bd39a7f8b4aca1c7c69481dbb5f9278014c3`
- `work/test_img.png` (input `10,362` B `a3560fc05ab6964ba1cb6511b633c9ed200b10885abbd2eadc184ac8ba848232`, recompressed in-place by `ect.exe -9` to `135` B): `63d0f66b1196ba802c98afa2caf6d331a06772fd639b7e82363276711c14c7cb`
- `work/test_img_guetzli.png` (input `10,362` B): `a3560fc05ab6964ba1cb6511b633c9ed200b10885abbd2eadc184ac8ba848232`
- `work/out.jpg` (`442` B, encoded on Linux by `guetzli_windows_x86-64.exe`): `72ba094e9df001ef538f1fb867721ba7127198c72311456b44b9446ed73afe39`
- `work/sample.txt` (input `3,584` B): `bc6044c87a3afc8f1414ef4f74d44ceaa7a7f694dc5a548cc98186eb919408c3`
- `work/sample.txt.gz` (`1,989` B, compressed on Linux by `ect.exe -gzip`; lossless round-trip verified): `938607e34ae8d0b4fd509761b3b8c61136b7ded990de633aa89b0cd899c96579`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs after wrapping the `use super::{...}` import onto one line).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`CLIPPY_PASS`, `0` warnings; `1m 05s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch49`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.01s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS`
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS`
- Cleanup:
  - `/tmp/al_batch49` removed inside WSL and verified absent (`CLEANUP_OK`).
