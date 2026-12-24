# Entry #833: M12 Batch 27 Real Win64 C++, LLVM, Raytracing, Denoising, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry833-m12-batch27-real-cpp-go-win32-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified **14 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / BSD-2-Clause)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/tmp/al_batch27/`, symlinked to `/mnt/d/AnotherLayer-cache/tmp-batch27/`, and never committed) spanning real human-written Intel C++/LLVM, Intel raytracing and denoising engines with `oneTBB`, and diverse Go software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`ispc/ispc` `v1.32.0`** (BSD-3-Clause, Intel C++ / LLVM 23.1.2): `ispc.exe`
2. **`RenderKit/embree` `v4.5.0`** (Apache-2.0, Intel C++ + `embree4.dll` + `tbb12.dll` + `tbbmalloc.dll`): `embree_info.exe`
3. **`RenderKit/oidn` `v2.5.1`** (Apache-2.0, Intel C++ + `OpenImageDenoise.dll` + `OpenImageDenoise_core.dll` + `OpenImageDenoise_device_cpu.dll` + `tbb12.dll`): `oidnDenoise.exe`, `oidnBenchmark.exe`
4. **`wazero/wazero` `v1.12.0`** (Apache-2.0, Go): `wazero.exe`
5. **`goreleaser/goreleaser` `v2.20.7`** (MIT, Go): `goreleaser.exe`
6. **`yannh/kubeconform` `v0.8.0`** (Apache-2.0, Go): `kubeconform.exe`
7. **`tomnomnom/gron` `v0.7.1`** (MIT, Go): `gron.exe`
8. **`hairyhenderson/gomplate` `v5.3.3`** (MIT, Go): `gomplate_windows-amd64.exe`
9. **`shenwei356/csvtk` `v0.39.0`** (MIT, Go): `csvtk.exe`
10. **`fortio/fortio` `v1.77.0`** (Apache-2.0, Go): `fortio.exe`
11. **`nats-io/natscli` `v0.5.2`** (Apache-2.0, Go): `nats.exe`
12. **`coredns/coredns` `v1.15.0`** (Apache-2.0, Go): `coredns.exe`
13. **`prometheus/alertmanager` `v0.35.1`** (Apache-2.0, Go): `amtool.exe`, `alertmanager.exe`
14. **`cloudflare/cfssl` `v1.7.2`** (BSD-2-Clause, Go): `cfssl-certinfo.exe`

Also tested and excluded from the strictly permissive pass count:
- **`bitwuzla/bitwuzla` `0.11.1`** (MIT source, **excluded** due to static LGPLv3 deps): `bitwuzla.exe --version` (`0.11.1`) and `--copyright` both exited `0` (`946` HLE calls, `0` errors, `444.55ms`), and its own `--copyright` banner reported static linkage against GMP and MPFR.

All prior M12 devlogs were checked first so no previously verified apps were repeated (`cwebp`/`dwebp`/`libwebp`, `draco`, `wabt`, `assimp`, `ktx`, `spirv-cross`, `capnp`, `flatc`, `protoc`, `putty`/`puttygen`, `compressonator`, `libexpat`/`xmlwf`, `openjpeg`, `nvtt`, `libdeflate`, `zlib-ng`, `sherpa-onnx`, `xmake`, `tinygo`, `z3`, `whisper.cpp`, `vcpkg`, `c3c`, `v`, `etcd`, `trivy`, `grype`, `glow`, `gum`, `croc`, `pocketbase`, `ko`, `lazydocker`, `osv-scanner`, `k9s`, `conftest`, `step`, `dlv`, `pdfcpu`, `fq`, `fx`, `ffuf`, `duf` were skipped).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch27.rs`)

Implemented **5 missing Win64 exports** (zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and the `msvcrt.dll | ucrtbase.dll | gdi32.dll`, `user32.dll | kernel32.dll | kernelbase.dll`, and `msvcp140.dll` arms of `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`ucrtbase.dll` / `msvcrt.dll` (2 exports):**
  - `_sopen_dispatch` (`api-ms-win-crt-stdio-l1-1-0.dll`): ANSI sibling of `human_cpp_batch12::hle_wsopen_dispatch`; validates `pfh` and `path`, sets `*pfh = -1` on error, and delegates to `cli_batch9_ext::hle_crt_sopen_s`. Unlocks `ispc.exe`.
  - `_control87` (`api-ms-win-crt-runtime-l1-1-0.dll`): delegates to `gui_apps_batch7::hle_controlfp` so callers share the tracked x64 floating-point control word. Unlocks `tbb12.dll`.
- **`kernel32.dll` / `kernelbase.dll` (2 exports):**
  - `CreateSemaphoreExA`: validates `dwFlags == 0`, `lMaximumCount > 0`, `0 <= lInitialCount <= lMaximumCount`, and non-null `lpName` pointer validity, then allocates a counting semaphore in the active `ThreadingRuntime` (falling back to a module-local runtime for standalone unit tests). Unlocks `tbb12.dll` and `embree4.dll`.
  - `GetEnabledXStateFeatures`: reports the live host CPU XState feature mask (bits 0 and 1 for x87/SSE, bit 2 for AVX, and bits 5-7 for AVX-512 opmask/ZMM when enabled via `std::arch::is_x86_feature_detected!`). Unlocks `OpenImageDenoise_device_cpu.dll`.
- **`msvcp140.dll` (1 export):**
  - `?_XGetLastError@std@@YAXXZ`: delegates to `cli_batch7_ext::hle_std_xout_of_range` with `c"Win32 GetLastError failure"`, matching the existing `msvcp140` noreturn error helpers. Unlocks `tbb12.dll`, `embree4.dll`, and `OpenImageDenoise_device_cpu.dll`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/tmp/al_batch27/work` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `ispc/ispc` `v1.32.0` (BSD-3-Clause, Intel C++ / LLVM 23.1.2)
- Unlocked by `api-ms-win-crt-stdio-l1-1-0.dll!_sopen_dispatch`.
- Imports: `347/347` across 19 DLLs (`hle=16`, `host=330`, `unresolved=0`, `92,930` relocs, `40,562` SEH entries, `0` AMD-only rewrite sites).
- `--version`: printed `Intel(r) Implicit SPMD Program Compiler (Intel(r) ISPC), 1.32.0 (build commit 2b17b0ef24032610 @ 20261013, LLVM 23.1.2)` (`exit_code=0`, `hle_calls=15639`, `wall=1039.85ms`).
- `sample.ispc -o sample.obj -h sample_ispc.h --target=sse4-i32x4`: compiled real SIMD kernel to valid AMD64 COFF object `sample.obj` (`1,677` B, magic `64860500`, 5 sections) and `sample_ispc.h` (`2,010` B) (`exit_code=0`, `hle_calls=1290841`, `wall=5720.85ms`).

### 2. `RenderKit/embree` `v4.5.0` (Apache-2.0, Intel C++ + `oneTBB`)
- Unlocked by `KERNEL32.dll!CreateSemaphoreExA`, `api-ms-win-crt-runtime-l1-1-0.dll!_control87`, and `MSVCP140.dll!?_XGetLastError@std@@YAXXZ`.
- Companion `tbb12.dll` passed standalone (`exit_code=0`, `124/124` imports, `unresolved=0`, `wall=157.42ms`).
- `embree_info.exe`: loaded `embree4.dll` + `tbb12.dll` + `tbbmalloc.dll` side-by-side and printed `Embree Ray Tracing Kernels 4.5.0 (3b7e4ee746ce8ed25b206fb2f4d2709e9f8109ce)`, `CPU: Raptor Lake (GenuineIntel)`, `Threads: 24`, `ISA: ... AVX F16C RDRAND AVX2 FMA3 LZCNT BMI1 BMI2`, `Tasking: TBB2022.3` (`exit_code=0`, `hle_calls=682`, `wall=4824.81ms`).
- Follow-up: `embree_minimal.exe` timed out (`>60s`) during execution under `--no-gpu`.

### 3. `RenderKit/oidn` `v2.5.1` (Apache-2.0, Intel C++ + `oneTBB`)
- Unlocked by `GetEnabledXStateFeatures` plus the `tbb12.dll` exports above.
- Companion `OpenImageDenoise_device_cpu.dll` passed standalone (`exit_code=0`, `wall=1019.63ms`).
- `oidnDenoise.exe --list_devices`: printed `Device 0`, `Name: 13th Gen Intel(R) Core(TM) i7-13700F`, `Type: CPU` (`exit_code=0`, `hle_calls=150`, `wall=7076.38ms`).
- `oidnBenchmark.exe -d cpu -r RT_hdr -s 64 64 -n 1 --threads 1`: exited `0` (`hle_calls=996`, `wall=4832.96ms`).
- Follow-up: `oidnDenoise.exe -d cpu --hdr noisy.pfm -o denoised.pfm -v 1` initialized `Intel(R) Open Image Denoise 2.5.1` (`AVX2`, `TBB2023.1`, `msec=866.9`) and then exited `1` with `Error: invalid PFM image` during PFM header reading.

### 4. `wazero/wazero` `v1.12.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `29,758` relocs).
- `version`: printed `1.12.0` (`exit_code=0`, `hle_calls=277`, `wall=186.27ms`).
- `compile add.wasm`: compiled valid 41-byte WebAssembly module exporting `add(i32, i32) -> i32` (`exit_code=0`, `hle_calls=417`, `wall=193.78ms`).

### 5. `goreleaser/goreleaser` `v2.20.7` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `534,284` relocs, `87,797` SEH entries).
- `--version`: printed `GitVersion: 2.20.7`, `GoVersion: go1.27.5`, `Platform: windows/amd64` (`exit_code=0`, `hle_calls=1872`, `wall=1031.05ms`).

### 6. `yannh/kubeconform` `v0.8.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `42,896` relocs).
- `-v`: printed `v0.8.0` (`exit_code=0`, `hle_calls=708`, `wall=251.81ms`).

### 7. `tomnomnom/gron` `v0.7.1` (MIT, Go)
- Imports: `39/39` (`unresolved=0`, `18,385` relocs).
- `--version`: printed `gron version dev` (`exit_code=0`, `hle_calls=276`, `wall=145.66ms`).
- Follow-up: `gron.exe sample.json` exited `3` with `failed to form statements: read sample.json: The handle is invalid.`

### 8. `hairyhenderson/gomplate` `v5.3.3` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `661,420` relocs, `96,585` SEH entries).
- `--version`: printed `gomplate version 5.3.3` (`exit_code=0`, `hle_calls=1617`, `wall=1141.60ms`).
- `-f sample.tmpl`: rendered Go template from disk and printed `ANOTHERLAYER BATCH 27 = 42` (`exit_code=0`, `hle_calls=2084`, `wall=1172.83ms`).

### 9. `shenwei356/csvtk` `v0.39.0` (MIT, Go)
- Imports: `48/48` (`unresolved=0`, `103,140` relocs).
- `version`: printed `csvtk v0.39.0` (`exit_code=0`, `hle_calls=620`, `wall=1785.99ms`).
- Follow-up: `csvtk.exe pretty sample.csv` printed the exact aligned 4-row table (`ispc`, `embree`, `oidn`, `wazero`) and then exited `4294967295` with `[ERRO] close /dev/stdout: Win32 error 0x000005B4.`

### 10. `fortio/fortio` `v1.77.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `83,316` relocs).
- `version`: printed `1.77.0` (`exit_code=0`, `hle_calls=1698`, `wall=2135.80ms`).

### 11. `nats-io/natscli` `v0.5.2` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `119,490` relocs).
- `--version`: printed `0.5.2` (`exit_code=0`, `hle_calls=1657`, `wall=436.19ms`).

### 12. `coredns/coredns` `v1.15.0` (Apache-2.0, Go)
- Imports: `50/50` (`unresolved=0`, `329,088` relocs, `79,467` SEH entries).
- `-version`: printed `CoreDNS-1.15.0`, `windows/amd64, go1.27.3, a6fde3f` (`exit_code=0`, `hle_calls=2330`, `wall=1213.23ms`).

### 13. `prometheus/alertmanager` `v0.35.1` (Apache-2.0, Go)
- Imports: `amtool.exe` `48/48` (`unresolved=0`, `108,688` relocs); `alertmanager.exe` `50/50` (`unresolved=0`, `191,044` relocs).
- `amtool.exe --version`: printed `amtool, version 0.35.1`, `go1.27.4`, `windows/amd64` (`exit_code=0`, `hle_calls=1215`, `wall=530.08ms`).
- `amtool.exe check-config alertmanager.yml`: validated config from disk and printed `Checking 'alertmanager.yml'  SUCCESS` (`1 receivers`, `exit_code=0`, `hle_calls=1164`, `wall=751.83ms`).
- `alertmanager.exe --version`: printed `alertmanager, version 0.35.1`, `go1.27.4`, `windows/amd64` (`exit_code=0`, `hle_calls=1495`, `wall=711.71ms`).

### 14. `cloudflare/cfssl` `v1.7.2` (BSD-2-Clause, Go)
- Imports: `48/48` (`unresolved=0`, `70,294` relocs).
- `-cert test.pem`: parsed X.509 ECDSA certificate from disk and emitted valid JSON (`common_name: "anotherlayer.batch27.local"`, `sigalg: "ECDSAWithSHA256"`, `exit_code=0`, `hle_calls=1179`, `wall=2267.26ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`embree_minimal.exe` timeout:** `embree_info.exe` passes cleanly after the `tbb12.dll` exports, while `embree_minimal.exe` timed out (`>60s`), likely waiting in TBB worker thread pool startup/synchronization in `al-runtime`.
2. **`oidnDenoise.exe -d cpu --hdr noisy.pfm`:** Initializes the full AVX2 + TBB2023.1 CPU device (`msec=866.9`) then reports `Error: invalid PFM image` while reading `noisy.pfm`.
3. **`gron.exe sample.json`:** Exited `3` with `read sample.json: The handle is invalid.`
4. **`csvtk.exe pretty sample.csv`:** Emitted the full formatted table and then failed on `close /dev/stdout: Win32 error 0x000005B4.`

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly outside the repo (`/tmp/al_batch27/` symlinked to `/mnt/d/AnotherLayer-cache/tmp-batch27/`, never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `ispc.zip` | 158,084,441 | `148d5cd96abe7501c730d5fbd00f1f0c893b96bfeada38d1811c9b6251e86a5c` | `https://github.com/ispc/ispc/releases/download/v1.32.0/ispc-v1.32.0-windows.zip` (BSD-3-Clause) |
| `embree.zip` | 79,499,766 | `06771c1463008e2fac2c9ae165902de302946f70b1b0fd21f91c55a4c88683f6` | `https://github.com/RenderKit/embree/releases/download/v4.5.0/embree-4.5.0.x64.windows.zip` (Apache-2.0) |
| `oidn.zip` | 56,619,412 | `f11f91bc072a5e3a564515724cb72ab8fcfbc445c84a84c197ff9b16cc01396f` | `https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x64.windows.zip` (Apache-2.0) |
| `wazero.zip` | 2,307,312 | `32342e7e6ffc6d1016ae35e9e15479ef718076f27afdad1e89bb1bb6796efeee` | `https://github.com/wazero/wazero/releases/download/v1.12.0/wazero_1.12.0_windows_amd64.zip` (Apache-2.0) |
| `goreleaser.zip` | 30,238,940 | `7c8eec455ecc93437efc4ce64c17d5f59a90f290f6b6c9b98cd91c94954d0c92` | `https://github.com/goreleaser/goreleaser/releases/download/v2.20.7/goreleaser_Windows_x86_64.zip` (MIT) |
| `kubeconform.zip` | 7,615,744 | `e3f56102bcf4f50b034a567e2482a1c5330799983ddd655952310211aef73d93` | `https://github.com/yannh/kubeconform/releases/download/v0.8.0/kubeconform-windows-amd64.zip` (Apache-2.0) |
| `gron.zip` | 3,954,441 | `5ed427a4a504d8e03a1770b71d4ad16a3764179e085b5ae84e51a57b299f300d` | `https://github.com/tomnomnom/gron/releases/download/v0.7.1/gron-windows-amd64-0.7.1.zip` (MIT) |
| `gomplate.zip` | 29,850,369 | `4b9d3bb2917dcb3780d9e890dfa5a8e0c0067d7b1e3b8128f93eaefe143471a9` | `https://github.com/hairyhenderson/gomplate/releases/download/v5.3.3/gomplate_windows-amd64.zip` (MIT) |
| `csvtk.tar.gz` | 11,867,077 | `9e818176b7f179de05ec508670e31585ed75760b745fa5e80a8a885b6d256038` | `https://github.com/shenwei356/csvtk/releases/download/v0.39.0/csvtk_windows_amd64.exe.tar.gz` (MIT) |
| `fortio.zip` | 7,272,437 | `c42aed51283836688fac82c305142e5187975e5b9d35606fad98ee0cd40ae61d` | `https://github.com/fortio/fortio/releases/download/v1.77.0/fortio_win_1.77.0.zip` (Apache-2.0) |
| `nats.zip` | 10,548,023 | `ac16f6e4ce9a2c48c0a8a18d0053c4e4acf5cfafc1dd35ed41587f20a07e92e4` | `https://github.com/nats-io/natscli/releases/download/v0.5.2/nats-0.5.2-windows-amd64.zip` (Apache-2.0) |
| `coredns.zip` | 24,051,421 | `873a0a73edba0930c05ec58f4c62cf1e6d19a4564a38e7914bd305e15912f52b` | `https://github.com/coredns/coredns/releases/download/v1.15.0/coredns_1.15.0_windows_amd64.zip` (Apache-2.0) |
| `alertmanager.zip` | 43,533,143 | `89deab50f465f3d7eb79f392d87493ac1972c6ffdefe617c0699458af933cfcf` | `https://github.com/prometheus/alertmanager/releases/download/v0.35.1/alertmanager-0.35.1.windows-amd64.zip` (Apache-2.0) |
| `cfssl-certinfo.exe` | 13,227,008 | `079763c4d5b44427be0b6805b880537fc8256e3e1a76d166359cb17a56628b7c` | `https://github.com/cloudflare/cfssl/releases/download/v1.7.2/cfssl-certinfo_1.7.2_windows_amd64.exe` (BSD-2-Clause) |
| `bitwuzla.zip` (excluded: LGPLv3 deps) | 5,560,880 | `09f3ba3303907e3e2d9745de93f0f1539daf5dc4fb9d58acbf66698de000578e` | `https://github.com/bitwuzla/bitwuzla/releases/download/0.11.1/Bitwuzla-Win64-x86_64-static.zip` (MIT + GMP/MPFR) |

### Key Extracted Binaries and Verified Outputs

- `ispc.exe` (`312,033,144` B): `3e65d9973c1dbfd3a08a3a9fe39e344d9d2bee82d4a7018fd7b9c8d518f3f540`
- `embree_info.exe` (`22,840` B): `eeb7ce296c25fb58bd0a93d5154f5daeda3b98d5b8484e90cc323f8919052369`
- `embree_minimal.exe` (`24,888` B): `b62e582e06a7195f1ba8391ee778a1cdf90021ba8aabf1119ea719f05f39cfe1`
- `embree4.dll` (`37,059,896` B): `9e6a217557a17161b3dc31cdf93e80681f72b4f0db2961d785c57d94b620e5a9`
- `tbb12.dll` (`348,008` B): `b24e99b40add5ce3132793c10f7325b8e9fdfb4db03465f5103cfb43146a5a9f`
- `tbbmalloc.dll` (`139,624` B): `673ab4205b7ee7ac45895560a7ff9608031fe4973c8b9878a025de7b0e8e4a1a`
- `oidnDenoise.exe` (`128,432` B): `2a82adf41a768313642a5a375c5ddf23b42e78564d6c76ad79542c4f0cd33445`
- `oidnBenchmark.exe` (`145,840` B): `6a386d13399c64421273292b1f81b94b71e64a1635cbc99c02b407b0f3992bf0`
- `OpenImageDenoise.dll` (`190,384` B): `64ceb78b1e10342a5323ead6f346d7f2b2e1c69fe17c399bebbcef3df26bed16`
- `OpenImageDenoise_core.dll` (`50,634,160` B): `18557e4424297ed892f2a0285dd565ec9065234a84bac1b84d16fd995371a422`
- `OpenImageDenoise_device_cpu.dll` (`663,984` B): `e22617f115ae4056c3417983545aebed1d75ac7c1baca086c39d18a84bf47d78`
- `wazero.exe` (`5,982,720` B): `a5fcab09ab22b6263048108f50d8930f7fd2ef98c167ebb0473e8aa0528fb27f`
- `goreleaser.exe` (`95,190,016` B): `be942f3de55cfc7b5c0fb81f95c088637c498148ae4b5b5c7fedad6d10ed9606`
- `kubeconform.exe` (`14,132,224` B): `642bf8ea0d614a8c75d2bd012eb6042a90589ff846c69f04863afa446b30f2c1`
- `gron.exe` (`7,050,752` B): `0a71ee15455ff202bfce1cf4f1b3b917db55ba0224e72339ea554d255b57412e`
- `gomplate_windows-amd64.exe` (`107,280,896` B): `1fef2088571b83aab44728ce8f5ad7d1f9510471b32ca99224ebcc6ffbda4a52`
- `csvtk.exe` (`29,058,048` B): `59bc580d2a40acc10b1316b8054957af2acfbe483033b6cde273df446a5bcb72`
- `fortio.exe` (`19,036,160` B): `bdea1f29936753a16484d4dbb91ddfbbb0773d17aafb6f51e233064104b846ca`
- `nats.exe` (`28,514,304` B): `cdd9dc4778de6261bae117ac2dcfb782bbae655f11a36ec7f42d0aa61ab02d28`
- `coredns.exe` (`79,691,264` B): `8b544eb7df51fc8342fb15c2671647a76235191c51de783dc1464f3911e1fe75`
- `amtool.exe` (`31,097,856` B): `1a2369df3efad8e74ef00a4ef204221d45db24ca9fecdc49f6339b17a0a121ae`
- `alertmanager.exe` (`55,133,184` B): `ac2f9266628a78dbe9b6ca4ad47a080dfd2ab7694e78a798062fb8df7ed2742c`
- `cfssl-certinfo.exe` (`13,227,008` B): `079763c4d5b44427be0b6805b880537fc8256e3e1a76d166359cb17a56628b7c`
- `work/sample.obj` (`1,677` B): `6806b7af415e01643c754bbc43a61e2b00e7f268f5e6857192cb71a664a942d7`
- `work/sample_ispc.h` (`2,010` B): `4813762d8cf27788c5a051e1cc2ee92eb2fde90f17692c2fdbdda63f9f15784c`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --all-targets -j 4 -- -D warnings`: passed (`0` code warnings).
  - `cargo test -p al-hle -j 4 --lib human_cpp_batch27`: passed (`4 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --lib -j 2 -- -D warnings`: passed (`0` warnings).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch27`: passed (`4 passed; 0 failed; 0 ignored; 0.14s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-833`: passed (`1834` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-833`: passed (`48` progress/trace files validated).
