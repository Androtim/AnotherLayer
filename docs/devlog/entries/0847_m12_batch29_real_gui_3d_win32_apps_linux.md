# Entry #847: M12 Batch 29 Real Win64 C++ 3D, Graphics, Font, Audio, Windowing, Zig, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry847-m12-batch29-real-gui-3d-win32-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified **18 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / Zlib)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/tmp/al_batch29/`, symlinked to `/home/androtim/al-cache/tmp-batch29/`, and deleted after verification, never committed) spanning real C++ 3D/VFX GUI tools, AMD FidelityFX graphics processing, SDL3 font/image/audio companion DLLs, Raylib MSVC16, GLFW, Zig language server, console editor, SVG renderer, and diverse Go infrastructure/dev software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`AcademySoftwareFoundation/MaterialX` `v1.39.6`** (Apache-2.0, C++ 3D/VFX PBR material viewer and node graph editor): `MaterialXView.exe`, `MaterialXGraphEditor.exe` (**unlocked by Batch 29**)
2. **`GPUOpen-Effects/FidelityFX-CLI` `v1.0.3`** (MIT, AMD C++ CAS/FSR1/WIC image CLI): `FidelityFX_CLI.exe`
3. **`libsdl-org/SDL_ttf` `release-3.2.2`** (Zlib, C TrueType font library): `SDL3_ttf.dll`
4. **`libsdl-org/SDL_image` `release-3.4.10`** (Zlib, C multi-format image library): `SDL3_image.dll`
5. **`libsdl-org/SDL_mixer` `release-3.2.6`** (Zlib core DLL only; optional codec DLLs such as `libgme.dll` excluded): `SDL3_mixer.dll`
6. **`raysan5/raylib` `6.2`** (Zlib, MSVC16 C 2D/3D graphics library): `raylib.dll`
7. **`glfw/glfw` `3.5.1`** (Zlib, C windowing/OpenGL library): `glfw3.dll`
8. **`zigtools/zls` `0.17.1`** (MIT, Zig language server): `zls.exe`
9. **`microsoft/edit` `v2.1.0`** (MIT, console text editor): `edit.exe`
10. **`linebender/resvg` `v0.51.0`** (Apache-2.0, SVG renderer): `resvg.exe`
11. **`twpayne/chezmoi` `v2.75.0`** (MIT, Go dotfile manager): `chezmoi.exe`
12. **`mvdan/gofumpt` `v0.12.0`** (BSD-3-Clause, Go formatter): `gofumpt.exe`
13. **`dominikh/go-tools` `2026.2.2`** (MIT, Go static analyzer): `staticcheck.exe`
14. **`prometheus/blackbox_exporter` `v0.30.0`** (Apache-2.0, Go network prober): `blackbox_exporter.exe`
15. **`goreleaser/nfpm` `v2.49.2`** (MIT, Go package builder): `nfpm.exe`
16. **`kubernetes-sigs/kind` `v0.33.0`** (Apache-2.0, Go Kubernetes-in-Docker CLI): `kind.exe`
17. **`k3d-io/k3d` `v5.9.0`** (MIT, Go k3s-in-Docker CLI): `k3d.exe`
18. **`projectdiscovery/httpx` `v1.13.1`** (MIT, Go HTTP toolkit): `httpx.exe`

All prior M12 devlogs (including Batches 12 through 28 and Entries #833/#842) were checked first so no previously verified apps were repeated (`openvkl`, `radeon_gpu_analyzer`, `otfcc`, `SDL3.dll` standalone, `rqlite`, `dolt`, `traefik`, `flux2`, `vhs`, `freeze`, `mage`, `reviewdog`, `ispc`, `embree`, `oidn`, `wazero`, `goreleaser`, `kubeconform`, `gron`, `gomplate`, `csvtk`, `fortio`, `natscli`, `coredns`, `alertmanager`, `cfssl`, `rguistyler`, `lazygit`, `harfbuzz`, `onnxruntime`/`sherpa-onnx` were skipped).

## New Win64 Export Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch29.rs`)

Implemented **1 missing Win64 export** (zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and the `msvcp140.dll` arm of `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`msvcp140.dll` (1 export, unlocks `MaterialXView.exe` and `MaterialXGraphEditor.exe`):**
  - `??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAJ@Z` (`std::basic_istream<char>::operator>>(long&)`): under the Win64 LLP64 ABI, `long` is signed 32-bit (`i32`), matching the exact size, range clamping, and stream-state behavior of `int` (`AEAH`). Delegates directly to the validated `human_cpp_batch2::hle_istream_ext_i32` implementation.

## Live-Verified Apps and Functional Outputs

All runs used `/home/androtim/al-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `AcademySoftwareFoundation/MaterialX` `v1.39.6` (Apache-2.0, C++ 3D/VFX)
- Previously blocked by 1 missing import (`MSVCP140.dll!??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAJ@Z`).
- `MaterialXView.exe --help`: printed full CLI usage including `--material`, `--mesh`, `--envRad`, `--shadowMap`, `--captureFilename`, and `--bakeFilename` (`exit_code=0`, `405/405` imports, `unresolved=0`, `7,048` relocs, `8,242` SEH entries, `hle_calls=827`, `wall=118.88ms`).
- `MaterialXGraphEditor.exe --help`: printed full CLI usage including `--material`, `--mesh`, `--uiScale`, `--pinsOnBorder`, and `--pinShape` (`exit_code=0`, `365/365` imports, `unresolved=0`, `4,970` relocs, `7,904` SEH entries, `hle_calls=628`, `wall=72.59ms`).

### 2. `GPUOpen-Effects/FidelityFX-CLI` `v1.0.3` (MIT, AMD C++ graphics CLI)
- `FidelityFX_CLI.exe` (no args): printed `FidelityFX-CLI 1.0.3` and full options (`EASU`/`FSR`/`FSR1`, `RCAS`, `CAS`, and WIC scalers).
- `FidelityFX_CLI.exe -Mode NearestNeighbor -Scale 128 128 out.png out_up.png`: scaled `64x64` PNG to `128x128` 8-bit RGBA PNG (`out_up.png`, `65,737` B, exact corner `(34, 68, 136, 255)` and center `(255, 170, 0, 255)`, `exit_code=0`, `68/68` imports, `hle_calls=26`, `wall=33.58ms`).
- `FidelityFX_CLI.exe -Mode CAS out.png out_cas.png`: ran `d3d11.dll` (`d3d11.dll=1`) CAS sharpening and wrote `64x64` 8-bit RGB PNG (`out_cas.png`, `12,420` B, corner `(35, 69, 138)` and center `(255, 170, 1)`, `exit_code=0`, `hle_calls=32`, `wall=746.91ms`).
- `FidelityFX_CLI.exe -Mode FSR -QualityMode Performance out.png out_fsr.png`: ran `d3d11.dll` (`d3d11.dll=1`) FSR1 scaling and wrote `128x128` 8-bit RGB PNG (`out_fsr.png`, `49,348` B, `223` unique byte values, `exit_code=0`, `hle_calls=33`, `wall=847.51ms`). See follow-up note below on grayscale channel output.

### 3. `libsdl-org/SDL_ttf` `release-3.2.2` (Zlib, C font rendering DLL)
- `SDL3_ttf.dll` (with companion `SDL3.dll` alongside): loaded cleanly standalone (`exit_code=0`, `2,366` relocs, `5,797` SEH entries, `hle_calls=47`, `dyn_load=3`, `dyn_proc=2`, `wall=81.48ms`; static `SDL3.dll` entries resolved at runtime from side-by-side `SDL3.dll`).

### 4. `libsdl-org/SDL_image` `release-3.4.10` (Zlib, C image decoding DLL)
- `SDL3_image.dll` (with companion `SDL3.dll` alongside): loaded cleanly standalone (`exit_code=0`, `1,542` relocs, `1,229` SEH entries, `hle_calls=47`, `dyn_load=3`, `dyn_proc=2`, `wall=60.31ms`).

### 5. `libsdl-org/SDL_mixer` `release-3.2.6` (Zlib core DLL only)
- `SDL3_mixer.dll` (with companion `SDL3.dll` alongside; optional codec DLLs excluded): loaded cleanly standalone (`exit_code=0`, `966` relocs, `1,180` SEH entries, `hle_calls=47`, `dyn_load=3`, `dyn_proc=2`, `wall=60.62ms`).

### 6. `raysan5/raylib` `6.2` (Zlib, MSVC16 C 2D/3D engine library)
- `raylib.dll`: loaded cleanly standalone (`exit_code=0`, `217/217` imports, `unresolved=0`, `1,658` relocs, `4,220` SEH entries, `wall=44.54ms`).

### 7. `glfw/glfw` `3.5.1` (Zlib, C windowing library)
- `glfw3.dll`: loaded cleanly standalone (`exit_code=0`, `172/172` imports, `unresolved=0`, `400` relocs, `456` SEH entries, `wall=25.37ms`).

### 8. `zigtools/zls` `0.17.1` (MIT, Zig language server)
- `zls.exe --version`: printed `0.17.1` (`exit_code=0`, `67/67` imports, `unresolved=0`, `2,218` relocs, `3,188` SEH entries, `hle_calls=65`, `wall=77.94ms`).

### 9. `microsoft/edit` `v2.1.0` (MIT, console text editor)
- `edit.exe --version`: printed `edit version 2.1.0` (`exit_code=0`, `112/112` imports, `unresolved=0`, `1,922` relocs, `392` SEH entries, `hle_calls=79`, `dyn_load=2`, `dyn_proc=4`, `wall=34.37ms`).

### 10. `linebender/resvg` `v0.51.0` (Apache-2.0, SVG renderer)
- `resvg.exe --version`: printed `0.51.0` (`exit_code=0`, `106/106` imports, `unresolved=0`, `6,480` relocs, `6,699` SEH entries, `hle_calls=89`, `wall=78.96ms`).
- `resvg.exe test.svg out.png`: rendered SVG (`#224488` background, `#ffaa00` circle) to valid `64x64` 8-bit RGBA PNG (`out.png`, `751` B, `98` unique bytes, `exit_code=0`, `hle_calls=371`, `wall=80.65ms`).

### 11. `twpayne/chezmoi` `v2.75.0` (MIT, Go dotfile manager)
- `chezmoi.exe --version`: printed `chezmoi version v2.75.0, commit 2db10fbbe519c47a6dededc29389ab90549dc44f, built at 2026-12-09T00:09:55Z, built by goreleaser` (`exit_code=0`, `50/50` imports, `193,276` relocs, `36,727` SEH entries, `hle_calls=1092`, `wall=357.75ms`).

### 12. `mvdan/gofumpt` `v0.12.0` (BSD-3-Clause, Go formatter)
- `gofumpt.exe -version`: printed `v0.12.0 (go1.27.1)` (`exit_code=0`, `49/49` imports, `16,106` relocs, `hle_calls=243`, `wall=51.66ms`).
- `gofumpt.exe unfmt.go`: formatted Go source from disk and printed `func main() { x := 1 + 2; println(x) }` (`exit_code=0`, `hle_calls=435`, `wall=63.56ms`).

### 13. `dominikh/go-tools` `2026.2.2` (MIT, Go static analyzer)
- `staticcheck.exe -version`: printed `staticcheck.exe 2026.2.2 (0.8.2)` (`exit_code=0`, `50/50` imports, `57,518` relocs, `9,141` SEH entries, `hle_calls=521`, `wall=121.16ms`).

### 14. `prometheus/blackbox_exporter` `v0.30.0` (Apache-2.0, Go network prober)
- `blackbox_exporter.exe --version`: printed `blackbox_exporter, version 0.30.0` (`go1.27.4`, `exit_code=0`, `50/50` imports, `131,608` relocs, `24,636` SEH entries, `hle_calls=736`, `wall=240.49ms`).
- `blackbox_exporter.exe --config.file=blackbox.yml --config.check`: validated config file from disk (`exit_code=0`, `hle_calls=759`, `wall=214.47ms`).

### 15. `goreleaser/nfpm` `v2.49.2` (MIT, Go package builder)
- `nfpm.exe --version`: printed banner and version (`exit_code=0`, `48/48` imports, `89,900` relocs, `17,421` SEH entries, `hle_calls=465`, `wall=175.08ms`).
- `nfpm.exe pkg -f nfpm.yaml -p deb -t test.deb`: built valid Debian binary package format 2.0 (`test.deb`, `470` B, `exit_code=0`, `hle_calls=743`, `wall=179.23ms`).

### 16. `kubernetes-sigs/kind` `v0.33.0` (Apache-2.0, Go Kubernetes-in-Docker CLI)
- `kind.exe version`: printed `kind v0.33.0 go1.26.7 windows/amd64` (`exit_code=0`, `48/48` imports, `44,216` relocs, `10,140` SEH entries, `hle_calls=285`, `wall=107.55ms`).

### 17. `k3d-io/k3d` `v5.9.0` (MIT, Go k3s-in-Docker CLI)
- `k3d.exe version`: printed `k3d version v5.9.0` and `k3s version v1.35.5-k3s1 (default)` (`exit_code=0`, `48/48` imports, `122,620` relocs, `24,827` SEH entries, `hle_calls=1344`, `wall=264.02ms`).

### 18. `projectdiscovery/httpx` `v1.13.1` (MIT, Go HTTP toolkit)
- `httpx.exe -version`: printed `[INF] Current Version: v1.13.1` (`exit_code=0`, `50/50` imports, `231,646` relocs, `35,323` SEH entries, `hle_calls=2528`, `wall=364.30ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`MaterialXView.exe` interactive `--no-gpu` startup:** After `--help` exits `0` cleanly, passing multi-token options such as `--screenWidth 320` or `--path ...` printed `Expected another token following command-line option` and proceeded into Mesa/EGL (`MESA: error: ZINK: failed to choose pdev` under `--no-gpu`, timing out after 10s). Needs investigation of `GetCommandLineW`/argument passing plus GPU-enabled Window/WGL testing.
2. **`FidelityFX_CLI.exe -Mode FSR` color channel quirk:** Under `--no-gpu`, `out_fsr.png` (`128x128`) had identical RGB triples (`corner=(34, 34, 34)`, `center=(255, 255, 255)`), unlike `out_up.png` (`(34, 68, 136)` / `(255, 170, 0)`) and `out_cas.png` (`(35, 69, 138)` / `(255, 170, 1)`). Likely a channel handling detail in the simulated D3D11 FSR1 EASU path; worth checking with a real GPU run.
3. **`charmbracelet/mods` `v1.8.1` (MIT, audited, not counted in the 18 passes):** `mods.exe --help` hung after writing default config output (expected interactive/stdin wait or runtime pipe behavior); `-v` prints the default YAML config and exits `1`.
4. **`capstone-engine/capstone` `6.0.0-Alpha11` (audited, skipped):** `capstone-6.0.0-Alpha11-Windows-x64.exe` is an installer bundle rather than a standalone PE64 CLI binary.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly outside the repo (`/tmp/al_batch29/` symlinked to `/home/androtim/al-cache/tmp-batch29/`, removed after verification, never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `materialx.zip` | 129,765,191 | `5b76dcf1cb2ce9d1298947551d401c73f81c8bb75c39f15a54d49d0d68faa34c` | `https://github.com/AcademySoftwareFoundation/MaterialX/releases/download/v1.39.6/MaterialX_Windows_VS2022_x64_Python314.zip` (Apache-2.0) |
| `fidelityfx-cli.zip` | 35,553 | `d280f245730c6d163c0e072a881ed4933b32e67b9de5494650119afa9649ea11` | `https://github.com/GPUOpen-Effects/FidelityFX-CLI/releases/download/v1.0.3/FidelityFX-CLI-v1.0.3.zip` (MIT) |
| `sdl3_ttf.zip` | 1,003,076 | `13455007029cf487c5aacaa6ff84406be78ffdbed08f933aba3668680ff245f8` | `https://github.com/libsdl-org/SDL_ttf/releases/download/release-3.2.2/SDL3_ttf-3.2.2-win32-x64.zip` (Zlib) |
| `sdl3_image.zip` | 3,714,258 | `41078c2b09c4ab7cefcd61865db03a714517f5660a3ddea984199768c8db6ce6` | `https://github.com/libsdl-org/SDL_image/releases/download/release-3.4.10/SDL3_image-3.4.10-win32-x64.zip` (Zlib) |
| `sdl3_mixer.zip` | 1,039,961 | `7248d1c57d62655b798d05f81bd39a8a8b6ff99ab5df272c16b3e34a42f43d89` | `https://github.com/libsdl-org/SDL_mixer/releases/download/release-3.2.6/SDL3_mixer-3.2.6-win32-x64.zip` (Zlib core DLL) |
| `sdl3.zip` (companion) | 1,168,379 | `274a51d063f1e66dc4a529af80e52e5f9de382be3f045b84f0560d76b277f417` | `https://github.com/libsdl-org/SDL/releases/download/release-3.4.22/SDL3-3.4.22-win32-x64.zip` (Zlib) |
| `raylib_msvc.zip` | 2,598,891 | `8467b5dd6db4d7ab942f3148a3d30d93be6ed9b2fab88069d177e59604268ebd` | `https://github.com/raysan5/raylib/releases/download/6.2/raylib-6.2_win64_msvc16.zip` (Zlib) |
| `glfw35.zip` | 2,968,293 | `34c6766043e09ad9c6e88b5636a5f34d1f2857aae828768c5bf2016dc8821a93` | `https://github.com/glfw/glfw/releases/download/3.5.1/glfw-3.5.1.bin.WIN64.zip` (Zlib) |
| `zls.zip` | 4,884,740 | `4944ca5a49d77f9728ed3e30eb052e91e102daab4f70c8a2399e12fabe86533f` | `https://github.com/zigtools/zls/releases/download/0.17.1/zls-x86_64-windows.zip` (MIT) |
| `edit.zip` | 1,245,636 | `2e3b14025766ca920d4cc88525002bcb451b97746a41d652a5fa2868abc35b9a` | `https://github.com/microsoft/edit/releases/download/v2.1.0/edit-2.1.0-x86_64-windows.zip` (MIT) |
| `resvg.zip` | 1,816,302 | `a8cf69ee6452141d1014db2474de27bdcbcc7c2c3f0985c30006282bce580762` | `https://github.com/linebender/resvg/releases/download/v0.51.0/resvg-win-x86_64.zip` (Apache-2.0) |
| `chezmoi.zip` | 17,096,086 | `ff4a64907b5070cc1015e1cd6f038e2b1241a44de9077ec6bf9524504e310870` | `https://github.com/twpayne/chezmoi/releases/download/v2.75.0/chezmoi_2.75.0_windows_amd64.zip` (MIT) |
| `gofumpt.exe` | 3,425,792 | `66bd679908b64864fc85417e7ea01148774b477364b9a02ab1c194333a55c997` | `https://github.com/mvdan/gofumpt/releases/download/v0.12.0/gofumpt_v0.12.0_windows_amd64.exe` (BSD-3-Clause) |
| `staticcheck.tar.gz` | 9,531,419 | `5f4f9491b41301e6a9d4de6f7542bd2efc1bfaf39e7cc52802d4db9e4a54e677` | `https://github.com/dominikh/go-tools/releases/download/2026.2.2/staticcheck_windows_amd64.tar.gz` (MIT) |
| `blackbox_exporter.tar.gz` | 18,408,258 | `c2b61af2d4a4f618372456440449236368fe14691fe8bfe04df51ae011984584` | `https://github.com/prometheus/blackbox_exporter/releases/download/v0.30.0/blackbox_exporter-0.30.0.windows-amd64.tar.gz` (Apache-2.0) |
| `nfpm.zip` | 8,289,185 | `bff0281ea31e9606b203809750309073b7a721bac09e6d866b9b917125c73aa0` | `https://github.com/goreleaser/nfpm/releases/download/v2.49.2/nfpm_2.49.2_Windows_x86_64.zip` (MIT) |
| `kind.exe` | 10,844,160 | `4b22adaa135368c5a465d56bbd8e520cbea87272a06ca00b6078e7b81515c9fc` | `https://github.com/kubernetes-sigs/kind/releases/download/v0.33.0/kind-windows-amd64` (Apache-2.0) |
| `k3d.exe` | 25,805,312 | `49d0b9c796f5b8ba6f58a1dd5469e8b7b34bf9b6ce9078633eedb2789680a034` | `https://github.com/k3d-io/k3d/releases/download/v5.9.0/k3d-windows-amd64.exe` (MIT) |
| `httpx.zip` | 18,566,774 | `fcc86df0f8d72e98c9e14f2c43f8022f947edf08e90885124b1af04add69605e` | `https://github.com/projectdiscovery/httpx/releases/download/v1.13.1/httpx_1.13.1_windows_amd64.zip` (MIT) |
| `mods.zip` (audit) | 10,994,921 | `ecad2f4d526bcb853b91136c2b40a123b0127edaca20945378986ceb6d89a52a` | `https://github.com/charmbracelet/mods/releases/download/v1.8.1/mods_1.8.1_Windows_x86_64.zip` (MIT) |
| `capstone.exe` (audit) | 5,944,299 | `7c611c9db6a27f600a947863cda48b4f08088dbd903f72c2c28c2c3f22763d30` | `https://github.com/capstone-engine/capstone/releases/download/6.0.0-Alpha11/capstone-6.0.0-Alpha11-Windows-x64.exe` |

### Key Extracted Binaries and Verified Outputs

- `MaterialXView.exe` (`3,930,112` B): `86fe1ad400323710c18c83c4d922d6cf13dbdd4c92e1b128bca02e555a40dbd3`
- `MaterialXGraphEditor.exe` (`3,149,312` B): `9272f8b1eeef87d457851e8a8ee6d8b9436c1f878834b0beafdcc17c44132e1a`
- `FidelityFX_CLI.exe` (`145,408` B): `0d0016683ab9331968b76963a8509b717d43652440f1adbf5a743aa2d950cbbd`
- `SDL3_ttf.dll` (`2,021,888` B): `95a20af07f194f057b6e778bee0ce608d3c90c3dbd64a4b5120dc4879f43a6be`
- `SDL3_image.dll` (`390,656` B): `dc552a8169ee6993b96c3b25a3893c776bc7f38d5b07f778bc393f6f7b0623dd`
- `SDL3_mixer.dll` (`455,168` B): `a5b00af676355a8f7048e42d949b2418c1c5ed733433360e691c1d6b0a26e9e3`
- `SDL3.dll` (`2,876,416` B): `6cffcf8abea2d0368ac7685e1e9bdf02a4f8d02bc33f623801f5898de70c9aa1`
- `raylib.dll` (`1,812,480` B): `d0d6830501bcd49a02912c15b24be105245e062ed3fad3ad8e568072027cfa3e`
- `glfw3.dll` (`234,496` B): `6544607ab346dc836ef1f9fd18bdc87fda80691d13bfac8e3d2dd032eba42139`
- `zls.exe` (`3,908,096` B): `a01fc412e92c4f429dfdd6129d23bfc56f1eee4ca46f2b4a3688efc9d0752624`
- `edit.exe` (`390,968` B): `4b168d48bbf3b3691e0c858c56b1d3eb974c13fe4cbbeeffa55ddc98673e8f87`
- `resvg.exe` (`4,228,608` B): `8073a55ddd245b317338e6ad6fdbbfc70a0b46976c25c2a16068dc60f2c27d46`
- `chezmoi.exe` (`44,751,360` B): `2cda441c398526eba1a57230871e64bffd296b656c416b804905e8e8d28d4151`
- `gofumpt.exe` (`3,425,792` B): `66bd679908b64864fc85417e7ea01148774b477364b9a02ab1c194333a55c997`
- `staticcheck.exe` (`17,345,536` B): `2638159ba027ddb905b7010337b90eac8f78dd22a9e1de85f338a9f11462dfde`
- `blackbox_exporter.exe` (`37,723,136` B): `89f8d30681101b95b4674a2d91a97e0c5c116b7ee2d195008a86e9339280a224`
- `nfpm.exe` (`20,901,888` B): `a7dde4aab2396c8f9eef793a5ffda61359d312aba05af9b82939c307090a9b27`
- `kind.exe` (`10,844,160` B): `4b22adaa135368c5a465d56bbd8e520cbea87272a06ca00b6078e7b81515c9fc`
- `k3d.exe` (`25,805,312` B): `49d0b9c796f5b8ba6f58a1dd5469e8b7b34bf9b6ce9078633eedb2789680a034`
- `httpx.exe` (`55,590,912` B): `b7d21ca3003c24b261bef79b610834431bd2c6f1ce88b73558335c7296e273de`
- `work/out.png` (`751` B): `603ebf63408a9152ca8304fb54862ba1518860e8a89253ded888bf2ac9d1558e`
- `work/out_up.png` (`65,737` B): `0e911c2154da6cc0804cd42d33bc2b678431e11f7cecc74b27de262ac17e0394`
- `work/out_cas.png` (`12,420` B): `aa76f6d4d85b7886fa3189d1ae39cdca6562cf22d9680e90c9115a2b1a38d3b3`
- `work/out_fsr.png` (`49,348` B): `44fddf8ee7ce191f4ea74a174874c9df0fff75e1be2fd2984035ca8367fcd3c9`
- `work/test.deb` (`470` B): `62a19ef74a71b9bccbacc11ab49660d8e8582d0b1cf3e6b809ed26725fae46e5`

## Verification

- `cargo fmt --all -- --check` (WSL): passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib -j 6 -- -D warnings`: passed (`0` code warnings; `2m 29s`; only incremental hardlink warnings from cross-volume cache).
  - `cargo test -p al-hle --lib human_cpp_batch29 -j 6`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/home/androtim/al-cache/target-wsl-slot2`):
  - `cargo build -p al-runtime --bin al-run -j 6`: passed (`2m 47s`).
  - `cargo clippy -p al-hle --all-targets -j 6 -- -D warnings`: passed (`0` warnings; `2m 14s`).
  - `cargo test -p al-hle --lib human_cpp_batch29 -j 6`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 6 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Cleanup: `/tmp/al_batch29` and `/home/androtim/al-cache/tmp-batch29` deleted cleanly.
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-847`: passed (`0` violations).
  - `xtask devlog-check --root D:\AnotherLayer-wt-847`: passed (`48` progress/trace files validated).
