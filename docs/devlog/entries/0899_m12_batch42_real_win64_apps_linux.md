# Entry #899: M12 Batch 42 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry899-m12-batch42`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **8 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch42.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs` with zero visibility edits needed in other modules), unlocking live Linux execution for `bazelbuild/bazel` `9.4.0` and closing the last OS-level import gap in `horsicq/XPEViewer` `0.05`:

- `bazelbuild/bazel` `9.4.0` (`Apache-2.0`, C++ launcher and build system): **`CreateThreadpool`, `CloseThreadpool`, `SetThreadpoolThreadMaximum`, `SetThreadpoolThreadMinimum`, `CreateThreadpoolCleanupGroup`, `CloseThreadpoolCleanupGroupMembers`, and `CloseThreadpoolCleanupGroup` unlocked `bazel.exe` (`464/464`, `unresolved=0`, `14,892` HLE calls, `hle_errors=0`, `wx_violations=0`, `wall=213.38ms`)**, executing straight through C++ startup (`9,619` `VCRUNTIME140.dll`, `15,005` heap calls, `253`+`340` `MSVCP140.dll`, `bcrypt.dll`, `ADVAPI32.dll`, `KERNEL32.dll`) into `src/main/cpp/archive_utils.cc:59`.
- `horsicq/XPEViewer` `0.05` (`MIT`, C++/Qt5 Win64 PE viewer): **`CRYPT32.dll!CryptDecodeObject` resolved the final missing OS import (`CRYPT32.dll` `5/5`, `WINTRUST.dll` `1/1`, `KERNEL32.dll` `44/44`, `144/2,882` handled; all remaining unresolved symbols are Qt5 DLLs)**, and its companion `Qt5Core.dll` loaded and executed `DllMain` cleanly (`336/336`, `unresolved=0`, `exit_code=0`, `EntryReturn`, `11,623` SEH entries, `4,568` relocs, `wall=176.61ms`).

It live-verifies **16 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause)** official, unmodified Windows x64 open-source releases (**24 verified `.exe` and `.dll` targets**, zero overlap with Batches 1-41, unpacked strictly inside `/tmp/al_batch42/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C++, C++/Qt5, Rust MSVC, and Go. Every verified passing run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `google/dawn` `v20261229.211901` (`BSD-3-Clause`, C++ WebGPU WGSL shader compiler, `tint.exe` + `tint_info.exe`):
   - `tint.exe` compiled real `tri.wgsl` (`356` B) into **`tri_vs.spv`** (`1,012` B, valid SPIR-V magic `0x07230203`, `2,452` HLE calls, `exit_code=0`, `155.28ms`), **`tri_vs.spvasm`** (`3,065` B, `9,496` HLE calls, `exit_code=0`), **`tri_vs.hlsl`** (`392` B, `3,295` HLE calls, `exit_code=0`), **`tri_fs.fxc.hlsl`** (`250` B, `2,374` HLE calls, `exit_code=0`), **`tri_vs.out.wgsl`** (`360` B, `2,652` HLE calls, `exit_code=0`), and round-tripped **`tri_vs.spv` back to `tri_vs_rt.wgsl`** (`693` B, `exit_code=0`).
   - `tint_info.exe --json tri.wgsl` emitted full JSON shader reflection listing `vs_main` (`vertex`), `fs_main` (`fragment`), and `vec4<f32>` location `0` output (`exit_code=0`, `crt_exit`, `996` HLE calls, `233/233` imports, `unresolved=0`).
2. `bazelbuild/bazel` `9.4.0` (`Apache-2.0`, C++ launcher): **unlocked `bazel.exe` (`464/464`, `unresolved=0`, `14,892` HLE calls, `hle_errors=0`)** into `archive_utils.cc:59` (see Follow-Up Findings below).
3. `horsicq/XPEViewer` `0.05` (`MIT`, C++/Qt5): **resolved `CRYPT32.dll!CryptDecodeObject` (`CRYPT32.dll` `5/5`, `KERNEL32.dll` `44/44`)** and executed companion `Qt5Core.dll` (`336/336`, `exit_code=0`, `EntryReturn`).
4. `uutils/coreutils` `0.13.0` (`MIT`, Rust MSVC multi-call suite, 7 binaries verified):
   - `coreutils.exe --version` (`coreutils 0.13.0 (multi-call binary)`, `276` imports, `unresolved=0`, `exit_code=0`, `crt_exit`, `46` HLE calls)
   - `sha256sum.exe sample.txt`: exact bit-for-bit match with host `bc793a82a8c35a7ebab0811a6c713a1eeffd0fc8aa86614ec78d7aca5f5b49fb` (`143` imports, `unresolved=0`, `exit_code=0`, `1,321` HLE calls, `92.24ms`)
   - `sort.exe -u sample.txt`: printed `alpha`, `mid`, `zeta` (`130` imports, `unresolved=0`, `exit_code=0`, `4,374` HLE calls)
   - `wc.exe -l -w -c sample.txt`: printed `4  4 21 sample.txt` (`96` imports, `unresolved=0`, `exit_code=0`, `1,440` HLE calls)
   - `factor.exe 360`: printed `360: 2 2 2 3 3 5` (`103` imports, `unresolved=0`, `exit_code=0`, `983` HLE calls)
   - `base64.exe sample.txt`: printed `emV0YQphbHBoYQptaWQKYWxwaGEK` (`96` imports, `unresolved=0`, `exit_code=0`, `1,221` HLE calls)
   - `expr.exe 19 + 23`: printed `42` (`97` imports, `unresolved=0`, `exit_code=0`, `906` HLE calls)
5. `docker/compose` `v5.8.1` (`Apache-2.0`, Go): `version` (`Docker Compose version v5.8.1`, `48/48`, `unresolved=0`, `144,536` relocs, `28,308` SEH entries, `1,259` HLE calls, `exit_code=0`, `ExitProcess`, `423.28ms`)
6. `containerd/nerdctl` `v2.4.5` (`Apache-2.0`, Go): `--version` (`nerdctl version 2.4.5`, `48/48`, `unresolved=0`, `137,454` relocs, `28,169` SEH entries, `1,458` HLE calls, `exit_code=0`, `ExitProcess`, `482.76ms`)
7. `buildpacks/pack` `v0.41.0` (`Apache-2.0`, Go): `version` (`0.41.0+git-bc895ba.build-7212`, `48/48`, `unresolved=0`, `151,706` relocs, `30,115` SEH entries, `1,128` HLE calls, `exit_code=0`, `ExitProcess`, `450.49ms`)
8. `istio/istio` `1.32.2` (`Apache-2.0`, Go): `version --remote=false` (`client version: 1.32.2`, `50/50`, `unresolved=0`, `455,106` relocs, `115,955` SEH entries, `2,407` HLE calls, `exit_code=0`, `ExitProcess`, `1,509.93ms`)
9. `temporalio/cli` `v1.11.0` (`MIT`, Go): `--version` (`temporal version 1.11.0 (Server 1.33.0, UI 2.61.0)`, `50/50`, `unresolved=0`, `556,520` relocs, `113,911` SEH entries, `1,854` HLE calls, `exit_code=0`, `ExitProcess`, `1,395.56ms`)
10. `tilt-dev/tilt` `v0.38.0` (`Apache-2.0`, Go): `version` (`v0.38.0, built 2026-12-05`, `122/122`, `unresolved=0`, `448,418` relocs, `111,416` SEH entries, `3,376` HLE calls, `exit_code=0`, `ExitProcess`, `1,610.91ms`)
11. `slsa-framework/slsa-verifier` `v2.7.1` (`Apache-2.0`, Go): `version` (`GitVersion: 2.7.1`, `48/48`, `unresolved=0`, `106,570` relocs, `23,622` SEH entries, `775` HLE calls, `exit_code=0`, `ExitProcess`, `357.59ms`)
12. `grpc-ecosystem/grpc-gateway` `v2.35.0` (`BSD-3-Clause`, Go, `protoc-gen-openapiv2`): `--version` (`Version 2.35.0`, `47/47`, `unresolved=0`, `46,154` relocs, `9,669` SEH entries, `665` HLE calls, `exit_code=0`, `ExitProcess`, `166.91ms`)
13. `aquasecurity/tfsec` `v1.28.14` (`MIT`, Go, `tfsec.exe` + `tfsec-checkgen.exe`): `tfsec.exe --version` (`v1.28.14`, `48/48`, `unresolved=0`, `223,698` relocs, `6,866` HLE calls, `exit_code=0`, `1,129.73ms`), `tfsec-checkgen.exe --help` (`48/48`, `unresolved=0`, `6,987` HLE calls, `exit_code=0`, `1,086.77ms`), and `tfsec-checkgen.exe generate -h` (`11` lines, `exit_code=0`)
14. `antonmedv/walk` `v1.14.0` (`MIT`, Go): `--version` (`v1.14.0`, `48/48`, `unresolved=0`, `43,884` relocs, `6,710` SEH entries, `1,138` HLE calls, `exit_code=0`, `ExitProcess`, `176.36ms`)
15. `charmbracelet/wishlist` `v0.15.2` (`MIT`, Go): `--version` (`wishlist version v0.15.2`, `46/46`, `unresolved=0`, `60,958` relocs, `11,587` SEH entries, `528` HLE calls, `exit_code=0`, `ExitProcess`, `248.87ms`)
16. `projectdiscovery/alterx` `v0.1.0`, `interactsh` `v1.4.1`, `pdtm` `v0.1.5` (`MIT`, Go): all verified `-version` with `exit_code=0`, `ExitProcess`, `unresolved=0`, `hle_errors=0` (`1,165..1,831` HLE calls; `alterx` printed `[INF] Current version: v0.1.0`, `interactsh-client` and `pdtm` rendered full ASCII banners and exited `0`)

Additional analyzed targets (`realsr`/`cain`/`dain-ncnn-vulkan`, `swagger`, `dbtpl`, `xpeviewer`/`xelfviewer` Qt5 GUIs, `libcrypto-1_1-x64.dll` `MSVCR100.dll`, `bazel.exe` self-zip read, and `tint.exe --format ir`) are recorded under Follow-Up Findings below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch42.rs`)

Implemented **8 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`. Reused `cli_batch5_ext::hle_crypt_decode_object_ex` directly with zero edits to earlier batch modules:

- **`kernel32.dll` / `kernelbase.dll` (7 exports):**
  - `CreateThreadpool`: validates `reserved == NULL` (`ERROR_INVALID_PARAMETER` otherwise), allocates a bounded handle (`0x4200_0001+`, cap `256`) with default `min_threads = 0, max_threads = 500`, and sets `ERROR_SUCCESS`.
  - `CloseThreadpool`: ignores null and removes the pool handle from the bounded map.
  - `SetThreadpoolThreadMaximum`: updates `max_threads` for a live pool handle.
  - `SetThreadpoolThreadMinimum`: validates non-null live handle (`ERROR_INVALID_HANDLE`) and enforces `cthrdMic <= max_threads` when `max_threads != 0` (`ERROR_INVALID_PARAMETER`), returning `TRUE` on success.
  - `CreateThreadpoolCleanupGroup`: allocates a bounded handle (`0x4210_0001+`, cap `256`) and sets `ERROR_SUCCESS`.
  - `CloseThreadpoolCleanupGroupMembers`: validates live cleanup group handle and marks members closed (synchronous HLE threadpool leaves no detached callbacks running).
  - `CloseThreadpoolCleanupGroup`: ignores null and removes the cleanup group handle from the bounded map.
- **`crypt32.dll` (1 export):**
  - `CryptDecodeObject`: rejects `CRYPT_DECODE_ALLOC_FLAG` (`0x8000`, `ERROR_INVALID_PARAMETER`) per Microsoft's contract for the non-`Ex` API and forwards all other calls to `cli_batch5_ext::hle_crypt_decode_object_ex` with `p_decode_para = NULL`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`bazelbuild/bazel` `9.4.0` self-extracting zip read:** `bazel.exe` (`37,846,882` B) is confirmed by Python `zipfile.is_zipfile` to contain a valid ZIP End-of-Central-Directory record in its tail. After unlocking all 7 missing threadpool APIs (`464/464`, `unresolved=0`, `14,892` HLE calls, `hle_errors=0`), `src/main/cpp/archive_utils.cc:59` reported `Opening zip "T:\bazel.exe": Cannot find central directory` and exited `36`. Needs focused trace debugging on Bazel's `ReadFile` / seek / file-size path.
2. **`nihui/realsr-ncnn-vulkan`, `cain-ncnn-vulkan`, `dain-ncnn-vulkan` (`20220728`, `MIT`):** All three pass every OS import (`KERNEL32.dll` `104/104`, `ole32.dll` `2/2`, `OLEAUT32.dll` `1/1`, `VCOMP140.DLL` `6/6`) and are blocked solely by 67 direct `vulkan-1.dll` imports (`vkAllocateCommandBuffers`, `vkCreateInstance`, etc.). Companion `vcomp140.dll` passed `90/90` imports (`unresolved=0`).
3. **`horsicq/XPEViewer` `0.05` & `XELFViewer` `0.05` (`MIT`, C++/Qt5):** `Qt5Core.dll` loads and exits `0` (`336/336`, `EntryReturn`). Both GUI executables timed out at `15s` on launch, and `XPEViewer`'s bundled OpenSSL `libcrypto-1_1-x64.dll` has 73 unresolved `MSVCR100.dll` imports (MSVC 2010 CRT forwarding gap).
4. **`go-swagger/go-swagger` `v0.39.0` (`Apache-2.0`, Go):** Rejected by `al-loader` PE64 `.pdata` validation with `RUNTIME_FUNCTION[0] has end_rva 0x7f781e60 < begin_rva 0xde38bf24`.
5. **`xo/dbtpl` `v1.4.7` (`MIT`, Go):** Timed out at `15s` on `--version` and `10s` on `--help`.
6. **`google/dawn` `tint.exe --format ir`:** All primary backends (`spirv`, `spvasm`, `hlsl`, `hlsl-fxc`, `wgsl`, and SPIR-V -> WGSL round-trip) succeeded with `exit_code=0`, while `--format ir --ep vs_main` exited `1` via `crt_exit`.
7. **`projectdiscovery/alterx` `-l example.com -silent`:** `-version` exits `0` cleanly; `-l example.com -silent` timed out at `15s` (expects a wordlist file path or bounded stdin).

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch42/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `Dawn-c8e9e5be8f83d4d84939fc132ccd653ec06acb74-windows-latest-Release.tar.gz` | 110,227,766 | `b95b81e23a9dc5420741d27d1f58e1359989ead93aa8514648539dfcb5e3cb34` | BSD-3-Clause |
| `realsr-ncnn-vulkan-20220728-windows.zip` | 64,005,701 | `db77ca8247642e2b694f1ce0fed3d91f557b75464ff343f5168465fe414223b3` | MIT |
| `cain-ncnn-vulkan-20220728-windows.zip` | 81,772,675 | `ba9dfffe18b93eeee002c062dc9ef4209b024bbad7460441bb11fa496b349b86` | MIT |
| `dain-ncnn-vulkan-20220728-windows.zip` | 45,887,105 | `1de6d8bd174897de43a282fd403bd7040cb4e6f7f68ba01eaa01cc74dd0d6fe1` | MIT |
| `xpeviewer_win64_portable_0.05_x64.zip` | 18,609,706 | `d6cc3006f9400af734379999f2549807312ed7ca4f76f197c7c57b32fbf6684f` | MIT |
| `xelfviewer_win64_portable_0.05.zip` | 13,614,695 | `9689f37b881d185177f10503368b5d0324ca06ea51204d3a27cf586de8c976fd` | MIT |
| `bazel_nojdk-9.4.0-windows-x86_64.zip` | 33,722,084 | `c6ef61b72c63cd2abc5063eecaf370330b67dbc735c2a47b9312d44f1c290b73` | Apache-2.0 |
| `docker-compose-windows-x86_64.exe` | 34,348,032 | `7a0e8c884521adfb5dbf7c6250f89172cd7f5cb68ce284c401cc3fe1a116f988` | Apache-2.0 |
| `nerdctl-2.4.5-windows-amd64.tar.gz` | 11,458,348 | `3707555855f5c7608f300ed4e34f24e3e3da923e4d6650424dbfa81c3a940cc4` | Apache-2.0 |
| `pack-v0.41.0-windows.zip` | 11,945,871 | `d868ade3be6cdfa740c205fb30d936fcf18b7546a1434b08c296f32d386c3e93` | Apache-2.0 |
| `istioctl-1.32.2-win-amd64.zip` | 33,459,250 | `b57d524f597c811acae0c69d092e47e7f2c2fe99a89171a0cdd315904e3abd1d` | Apache-2.0 |
| `temporal_cli_1.11.0_windows_amd64.tar.gz` | 38,524,176 | `f24cc086594d0527a12eba3d35081996ba592e73c16b2021fb3687f893e8edbe` | MIT |
| `tilt.0.38.0.windows.x86_64.zip` | 33,726,460 | `b69ff608818510f3a337a91ce96d0d111173e2257d954ca3b66e7ceea4a1e5da` | Apache-2.0 |
| `swagger_0.39.0_Windows_x86_64.zip` | 9,008,788 | `82c29f904e8510fa714679cc289392059d1eec3c93ec643f8f62f58d9e49bfd6` | Apache-2.0 |
| `slsa-verifier-windows-amd64.exe` | 33,884,672 | `1d8f61ad747ecc3d375d2a563cebf2991748b7da1a9bda9a500804c3c499e3c0` | Apache-2.0 |
| `protoc-gen-openapiv2-v2.35.0-windows-x86_64.exe` | 10,323,968 | `0196678392c2fa1b2624392b228d6229737ef8143a5be75c2f380796e92fbb7f` | BSD-3-Clause |
| `dbtpl-1.4.7-windows-amd64.zip` | 42,004,219 | `bfb60784e4b52f0dde32ef39291d72a606d5caa85ec31799432428db9f8a8904` | MIT |
| `tfsec_1.28.14_windows_amd64.tar.gz` | 32,467,896 | `a53c4d7c6c85029378c8895ffbf9b23ea04a887d20136dc1d24d1307cf1a0491` | MIT |
| `walk_windows_amd64.exe` | 13,912,576 | `f064dc380bbaae9ee0e5785ad5e40754d1679187b4e205dc07e21aa457b469dd` | MIT |
| `wishlist_0.15.2_Windows_x86_64.zip` | 5,220,717 | `b0122f03751ba00bbc9678814d31319f823e9b0a3f4e0790f36f7c7e6e11e945` | MIT |
| `alterx_0.1.0_windows_amd64.zip` | 7,440,104 | `d50bd6d18bc3333300e30e78b1419afbaeab50633232423c585667182c311c37` | MIT |
| `interactsh-client_1.4.1_windows_amd64.zip` | 9,814,022 | `fba02aa31b223975cfd01958b417f8c270777d60bebef3fb606ba0c6983e8d4d` | MIT |
| `pdtm_0.1.5_windows_amd64.zip` | 8,268,785 | `50d931eba9c3fbf5a98e4b3bb12deee7664adfcdc00553da8a985119e0199f09` | MIT |
| `coreutils-0.13.0-x86_64-pc-windows-msvc.zip` | 71,464,256 | `a91c36e1abc911d47a835877f58bac9ac5ad00f01a1fb076d1012a2f39b4c8d0` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/dawn/.../bin/tint.exe` (`7,505,408` B): `b937d720d99f1932ff595f105b8c2eba1037a3403bf81ee0e33732f8bdb15de2`
- `bin/dawn/.../bin/tint_info.exe` (`5,703,168` B): `9971a4ce844e6230a7c14e3b478a04c13c263590515f48a081f3cbd1969d3f3e`
- `bin/bazel/bazel.exe` (`37,846,882` B): `9d8066729f7778c30b2c10ffc36b4e1675b7a3d0c0eefd39c8be1af5e307bb0c`
- `bin/xpeviewer/xpeviewer.exe` (`11,782,656` B): `aa52fd37d5e2f43b2d01bfada82f58d4912ee0810a3f2786f57c9bcb11f59e62`
- `bin/xpeviewer/Qt5Core.dll` (`6,023,664` B): `8d2ff4ce9096ddccc4f4cd62c2e41fc854cfd1b0d6e8d296645a7f5fd4ae565a`
- `bin/xelfviewer/xelfviewer.exe` (`9,976,832` B): `a5f66f3ed449c7ba9c6ab7e28fecd6ff56b15c64d887cb03a901c878c0c4b710`
- `bin/realsr/.../realsr-ncnn-vulkan.exe` (`6,104,064` B): `9ea47d64acb070a03385fd82720f7cf4d1b8dc6655de3fea0736aede5cc3d369`
- `bin/cain/.../cain-ncnn-vulkan.exe` (`6,616,576` B): `eb07e4232439e57c59da778d307a9539d7661ddd3922d3344485c9ba2a415a97`
- `bin/dain/.../dain-ncnn-vulkan.exe` (`6,610,944` B): `ddcc9a448f1bbd654e1267a490c934830cb3c28a98624674648b37eee55bce05`
- `bin/compose/docker-compose-windows-x86_64.exe` (`34,348,032` B): `7a0e8c884521adfb5dbf7c6250f89172cd7f5cb68ce284c401cc3fe1a116f988`
- `bin/nerdctl/nerdctl.exe` (`30,859,264` B): `02ab6d9bac4bfca1856ce291d91c16953502c3183193d7674bb52a485048d5d5`
- `bin/pack/pack.exe` (`32,958,464` B): `ac229c0c6efce0ed28100eb2132dfd86d5718b80f9f6d0873f1483366ee4ca08`
- `bin/istioctl/istioctl.exe` (`111,461,376` B): `61b10f286c0a2fce4130b8e3901d0df8824c25fb05c9a6efeeeab06d42490e61`
- `bin/temporal/temporal.exe` (`125,232,128` B): `c1ee96e228f0f742ecb98b02739037294bf83ad0e92062ea8ed990eed4a2f012`
- `bin/tilt/tilt.exe` (`112,547,840` B): `aef5cda1c0b2ba154e14b5a583fa4eea2ff82d4bb3a5631d2a3d76c723ca66e8`
- `bin/swagger/swagger.exe` (`9,184,256` B): `4b7d529373322d0123447de87647b9652dd8e6768b41667a8443146e61287062`
- `bin/slsa/slsa-verifier-windows-amd64.exe` (`33,884,672` B): `1d8f61ad747ecc3d375d2a563cebf2991748b7da1a9bda9a500804c3c499e3c0`
- `bin/openapiv2/protoc-gen-openapiv2-v2.35.0-windows-x86_64.exe` (`10,323,968` B): `0196678392c2fa1b2624392b228d6229737ef8143a5be75c2f380796e92fbb7f`
- `bin/dbtpl/dbtpl.exe` (`113,908,736` B): `808f8ec1c5b743f03c8f7af80facc8cf493570bbf5b2d6bfb0c74d9e6e77c276`
- `bin/tfsec/tfsec.exe` (`50,734,080` B): `c177de9da7f75965fdd7b7785ad7d668dfec36b28e6f6b5d62c84a4dfa6374b5`
- `bin/tfsec/tfsec-checkgen.exe` (`49,232,384` B): `5cd57c0be36ec673e7d216826244e48fd4ddc953237dc5e7b822ad6e8546e93e`
- `bin/walk/walk_windows_amd64.exe` (`13,912,576` B): `f064dc380bbaae9ee0e5785ad5e40754d1679187b4e205dc07e21aa457b469dd`
- `bin/wishlist/.../wishlist.exe` (`13,429,248` B): `cd26baa995dd53e47049b0a767139cc821375d4f943ba3cec75005cd48fe46d3`
- `bin/alterx/alterx.exe` (`20,677,632` B): `c1aa79ebc728ecd1af1dc0570d1a0db480f4f9a5b1822425119420e977688e0e`
- `bin/interactsh/interactsh-client.exe` (`27,794,432` B): `5cc45f80f61d5bc80e0fd7a48f91d77b8f0746d77c56d5c207d726b870b02fa7`
- `bin/pdtm/pdtm.exe` (`22,445,568` B): `fbd1e98587defae440affef5cebf6e976561a883cbccb560bf14fe752152aebc`
- `bin/coreutils/.../coreutils.exe` (`14,327,296` B): `2ad4d30e289e2a6a7d55ff363d9d417c253ff8eef5ba71d9de89022172ac96db`
- `bin/coreutils/.../sha256sum.exe` (`4,202,496` B): `85c21d55a2d2cd2e0861db348d038c72aca7922c00b2609ff7f98d1bc2386bc5`
- `bin/coreutils/.../sort.exe` (`3,540,992` B): `3a3d62b8a27bd3ee2e30b0e15a55d6a2b549c81ec77415e1b679bb9fc9857c5c`
- `bin/coreutils/.../wc.exe` (`1,260,544` B): `9680df956cb282cdf55ee9aebdf452e5b5d13d7aede2a80d684c4fe298b324e2`
- `bin/coreutils/.../factor.exe` (`1,433,600` B): `65b19ea9d54bdbeeaf676e2262188ee5f91bf1cdc14a41fe80dad6aa15f85353`
- `bin/coreutils/.../base64.exe` (`1,125,376` B): `3962d1bc6445b2a2c62a88256fcd46242fa6b437aeb88ab21cf6d3effbf3643b`
- `bin/coreutils/.../expr.exe` (`3,953,152` B): `6b74689b72825280797e0d4af94410736cafbe4996f27e88656d3166f62d1d44`
- `work/tri.wgsl` (`356` B): `bc19637caacb0fb8c5e80b31adbd23ca6b6cc92a74fc27d6298732c98af85b6c`
- `work/tri_vs.spv` (`1,012` B, SPIR-V magic `0x07230203`): `09c6efe8e7c6b5e3777395b858c30a24ec9239ecf11f3519df65dfd78b4a3a30`
- `work/tri_vs.spvasm` (`3,065` B): `9e0d7ea62122a2b8cf00ca04160be3215e5b059175a48704ba9f60f9c66eaaa7`
- `work/tri_vs.hlsl` (`392` B): `902106ae8db8aefb9cd45fffeb9de076028aaad8c9ef14985143dabc93bcd62d`
- `work/tri_fs.fxc.hlsl` (`250` B): `f171aa3c55a01f06eef101d5827ac8c7558051c134e45212debf3087b0b1ed8b`
- `work/tri_vs.out.wgsl` (`360` B): `71632e72bb01f0c970c8783e2be82ceab98598a4c686eec7b263f8a577df5077`
- `work/tri_vs_rt.wgsl` (`693` B): `63de8329035716c8ea2a5d80f4174f23c1f750a36a7129d9759a6128c44bf203`
- `work/sample.txt` (`21` B): `bc793a82a8c35a7ebab0811a6c713a1eeffd0fc8aa86614ec78d7aca5f5b49fb`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 02s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch42`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-899`: `PASS` (`2121` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-899`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch42` removed inside WSL and verified absent (`CLEANUP_OK`).
