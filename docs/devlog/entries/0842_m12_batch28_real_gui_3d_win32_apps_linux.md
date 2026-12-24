# Entry #842: M12 Batch 28 Real Win64 C++, Raytracing, GPU Compiler, Win32, Font, SDL3, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry842-m12-batch28-real-gui-3d-win32-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified **12 strictly permissive (MIT / Apache-2.0 / Zlib)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/tmp/al_batch28/`, symlinked to `/mnt/d/AnotherLayer-cache/tmp-batch28/`, and never committed) plus audited 3 additional notable GUI/Win32/raytracing bundles spanning Intel C++ volumetric raytracing, AMD C++ GPU shader compilers (non-Qt MIT CLI tools only), Microsoft C++ Win32 console host, Raylib C Win32 GUI, C OpenType font compilation, SDL3, and diverse Go database/networking/dev software under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`RenderKit/openvkl` `v2.0.2`** (Apache-2.0, Intel C++ volumetric raytracing + `openvkl.dll` + `rkcommon.dll` + `embree4.dll`): `vklMinimal_01.exe`, `vklExamplesCPU.exe`, `vklTestsCPU.exe`
2. **`GPUOpen-Tools/radeon_gpu_analyzer` `2.15.1`** (MIT CLI/compiler binaries only; Qt6 LGPLv3 GUI `RadeonGPUAnalyzer.exe` excluded): `amdllpc.exe`, `amdgpu-dis.exe`, `dx12_backend.exe`, `dx11_adapter.exe`, `dxc.exe` (with `dxcompiler.dll` + `dxil.dll`), `glc.exe`
3. **`caryll/otfcc` `v0.10.4`** (Apache-2.0, C OpenType font compiler/decompiler): `otfccbuild.exe`, `otfccdump.exe`
4. **`libsdl-org/SDL` `release-3.4.22`** (Zlib, C multimedia/windowing library): `SDL3.dll`
5. **`rqlite/rqlite` `v10.10.2`** (MIT, Go + C SQLite Raft DB): `rqlite.exe`, `rqlited.exe`
6. **`dolthub/dolt` `v2.9.1`** (Apache-2.0, Go Git-for-data SQL DB): `dolt.exe`
7. **`traefik/traefik` `v3.8.3`** (MIT, Go reverse proxy): `traefik.exe`
8. **`fluxcd/flux2` `v2.10.2`** (Apache-2.0, Go GitOps CLI): `flux.exe`
9. **`charmbracelet/vhs` `v2.0.1`** (MIT, Go terminal recorder): `vhs.exe`
10. **`charmbracelet/freeze` `v0.2.2`** (MIT, Go code screenshot generator): `freeze.exe`
11. **`magefile/mage` `v1.17.2`** (Apache-2.0, Go build tool): `mage.exe`
12. **`reviewdog/reviewdog` `v0.21.3`** (MIT, Go code review runner): `reviewdog.exe`

Also unlocked / audited and documented as follow-ups or license exclusions (not counted in the 12 clean `exit_code=0` permissive passes):
- **`microsoft/terminal` `v1.25.3551.0`** (MIT, C++ Win32 GUI/console host): `human_cpp_batch28` cleared all 3 missing startup imports for `OpenConsole.exe` (`IsTokenRestricted`, `ImmDisableIME`, `IsWinEventHookInstalled`), which now runs 56-60 HLE calls with `hle_errors=0` before exiting `0xd000003a` without a parent console pipe; `wt.exe --help` resolves `74/74` imports (`unresolved=0`, `exit_code=1`). `WindowsTerminal.exe` needs 9 additional WinRT/AppModel/UxTheme/COM exports.
- **`raysan5/rguilayout` `4.0`** (Zlib, C Raylib Win32 GUI editor): resolves `219/219` imports (`unresolved=0`, `1,520` functions) and timed out (>15s) inside its interactive OpenGL loop under `--no-gpu`.
- **`RenderKit/ospray` `v3.2.0`** (**excluded** from strictly permissive pass count): the prebuilt Windows zip ships under an Intel Binary Software License Agreement rather than pure Apache-2.0 (due to bundled SYCL/CUDA/HIP binary runtimes). `ospBenchmark.exe` went from 4 missing imports down to 2 (`MSVCP140.dll!?_Init_dtor@Init@ios_base@std@@CAXPEAV123@@Z` and `SHLWAPI.dll!SHGetValueA`).

All prior M12 devlogs (including Batches 12 through 27) were checked first so no previously verified apps were repeated (`basis_universal`, `openexr`, `notepad4`, `lite-xl`, `rfxgen`, `rtexviewer`, `riconpacker`, `curl`, `libarchive`, `premake`, `love2d`, `micro`, `cactusviewer`, `putty`, `compressonator`, `DirectXTex`, `DirectXMesh`, `ispc`, `embree`, `oidn`, `wazero`, `goreleaser`, `kubeconform`, `gron`, `gomplate`, `csvtk`, `fortio`, `natscli`, `coredns`, `alertmanager`, `cfssl` were skipped).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch28.rs`)

Implemented **16 missing Win64 exports** (zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and the `advapi32.dll`, `user32.dll | kernel32.dll | kernelbase.dll`, `winmm.dll | dbghelp.dll | imm32.dll | ...`, `d3dcompiler_47.dll | ...`, and `msvcp140.dll` arms of `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`user32.dll` (2 exports):**
  - `RemovePropA`: handles both integer atoms (`< 0x10000`) and ANSI property strings by converting to UTF-16LE and delegating to `RemovePropW`. Unlocks `vklExamplesCPU.exe`.
  - `IsWinEventHookInstalled`: reports `0` (no external accessibility WinEvent hooks attached inside the isolated sandbox). Unlocks `OpenConsole.exe`.
- **`advapi32.dll` (`api-ms-win-security-base-l1-1-0.dll`, 1 export):**
  - `IsTokenRestricted`: validates handle non-nullness (sets `ERROR_INVALID_HANDLE` if null) and reports unrestricted status (`0`, `ERROR_SUCCESS`) for sandbox tokens. Unlocks `OpenConsole.exe`.
- **`imm32.dll` (1 export):**
  - `ImmDisableIME`: succeeds cleanly (`1`) for headless/non-IME sessions. Unlocks `OpenConsole.exe`.
- **`kernel32.dll` / `kernelbase.dll` (5 exports, unlocking AMD `glc.exe`):**
  - `CallNamedPipeA` (`HleStubbed`): validates buffers/out-pointer, clears `*lpBytesRead = 0`, sets `ERROR_FILE_NOT_FOUND`, and returns `0` (no external host named-pipe servers exposed).
  - `GetFinalPathNameByHandleA`: delegates to `GetFinalPathNameByHandleW`, grows buffer if needed, converts UTF-16LE to UTF-8/ANSI, and honors Win32 buffer sizing rules.
  - `GetStringTypeExA`: converts ANSI/UTF-8 input slice to UTF-16LE and delegates to `human_cpp_batch4::hle_get_string_type_ex_w`.
  - `LCMapStringA`: converts ANSI/UTF-8 input to UTF-16LE, queries and maps via `cli_batch_ext::hle_lc_map_string_ex`, converts back, and honors `cchDest == 0` length queries.
  - `OpenEventA`: converts ANSI name to UTF-16LE and delegates to `cli_batch8_ext::hle_open_event_w`.
- **`d3dcompiler_47.dll` (`46`/`43`/unversioned, 1 export, unlocking AMD `dx12_backend.exe`):**
  - `D3DDisassemble`: validates pointers/size, parses DXBC container chunks via `d3dcompiler_com::parse_dxbc_view`, formats readable chunk disassembly plus optional comments, and returns a real `ID3DBlob` COM object via `d3dcompiler_ext.create_blob`.
- **`msvcp140.dll` (6 exports, unlocking `vklTestsCPU.exe`, AMD `amdgpu-dis.exe`, and `dx12_backend.exe`):**
  - `??1Init@ios_base@std@@QEAA@XZ`: no-op destructor preserving static standard streams.
  - `?_Init_ctor@Init@ios_base@std@@CAXPEAV123@@Z`: triggers initialization of `human_cpp_batch2` `cin`/`cout`/`cerr` singletons.
  - `?clog@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A`: reuses the `human_cpp_batch2` `std::cerr` singleton object.
  - `?rdbuf@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@PEAV32@@Z`: swaps `_Mystrbuf` at `+0x48`, updates `ios_base::_Mystate` at `+0x10` (`goodbit` / `badbit`), and returns the prior streambuf pointer.
  - `?_Xoverflow_error@std@@YAXPEBD@Z`: delegates to `cli_batch7_ext::hle_std_xout_of_range`.
  - `?rdstate@ios_base@std@@QEBAHXZ`: reads `ios_base::_Mystate` at `+0x10` (returning `IOS_BADBIT` for invalid pointers).

## Live-Verified Apps and Functional Outputs

All runs used `/home/androtim/al-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` from `/tmp/al_batch28/work` with `wx_violations=0`, `rows_lost=0`, and `hle_errors=0`.

### 1. `RenderKit/openvkl` `v2.0.2` (Apache-2.0, Intel C++ volumetric raytracing)
- Unlocked by `USER32.dll!RemovePropA` plus the 4 `MSVCP140.dll` iostream exports.
- `vklMinimal_01.exe`: rendered ANSI 24-bit truecolor volumetric frame (`exit_code=0`, `83/83` imports, `hle_calls=102437`, `wall=529.16ms`).
- `vklExamplesCPU.exe --help`: printed full renderer usage including `density_pathtracer_ispc`, `hit_iterator_renderer`, and `ray_march_iterator` (`exit_code=0`, `hle_calls=612`, `wall=4198.45ms`).
- `vklTestsCPU.exe --list-test-names-only`: listed all 47 Catch2 volumetric test names (`rc=47`, `hle_calls=8471`, `wall=2406.52ms`). See follow-up below on running test `Alignment`.

### 2. `GPUOpen-Tools/radeon_gpu_analyzer` `2.15.1` (MIT CLI/compiler binaries; Qt6 GUI excluded)
- Unlocked by `MSVCP140.dll!?_Xoverflow_error@std@@YAXPEBD@Z`, `MSVCP140.dll!?rdstate@ios_base@std@@QEBAHXZ`, `D3DCOMPILER_47.dll!D3DDisassemble`, and the 5 `KERNEL32.dll` ANSI exports.
- `amdllpc.exe --version`: printed `LLVM version 23.0.0git`, `Optimized build` (`exit_code=0`, `171/171` imports, `26` AMD-only insn rewrites, `104,481` SEH entries, `hle_calls=6472`, `wall=990.22ms`).
- `amdgpu-dis.exe --version`: printed `AOMP-23.0-60` / `LLVM version 23.0.0git` (`exit_code=0`, `218/218` imports, `hle_calls=115`, `wall=253.25ms`).
- `dx12_backend.exe --help`: printed full CLI usage (`exit_code=0`, `207/207` imports, `hle_calls=5395`, `wall=53.94ms`).
- `dx11_adapter.exe --list-adapters`: exited `0` (`78/78` imports, `hle_calls=19`, `live_com_leaked=1`, `wall=45.17ms`).
- `dxc.exe --version`: printed `dxcompiler.dll: 1.8 - 1.8.2502.8 (b4711839e); dxil.dll: 1.8(1.8.2502.8)` (`exit_code=0`, `173/173` imports, `hle_calls=920`, `wall=561.33ms`).
- `dxc.exe -T vs_6_0 -E main -Fo tri.dxil tri.hlsl`: compiled real HLSL vertex shader from disk to valid `DXBC` binary `tri.dxil` (`2,824` B, `exit_code=0`, `hle_calls=11346`, `wall=1255.05ms`).
- `glc.exe -h`: resolved `236/236` imports (`410,544` relocs, `41,231` SEH entries, `hle_calls=1024`, `wall=464.64ms`) and printed full AMD GPU compiler usage (`exit_code=0xffffffff` as expected for `-h`).

### 3. `caryll/otfcc` `v0.10.4` (Apache-2.0, C OpenType font compiler/decompiler)
- `otfccbuild.exe --version` & `otfccdump.exe --version`: printed `This is Polymorphic otfccbuild/otfccdump, version 0.10.4.` (`exit_code=0`, `90/90` imports).
- `otfccbuild.exe mini.otd -o mini.ttf`: compiled JSON font spec to valid TrueType `mini.ttf` (`628` B, sfnt magic `00010000000a0080`, `exit_code=0`, `hle_calls=1123`, `wall=161.10ms`).
- `otfccdump.exe mini.ttf -o mini_roundtrip.otd`: decoded `mini.ttf` back to valid JSON `mini_roundtrip.otd` (`2,189` B, tables `['OS_2', 'cmap', 'glyf', 'glyph_order', 'head', 'hhea', 'maxp', 'name', 'post']`, `glyph_order: ['.notdef', 'A']`, `cmap: {'65': 'A'}`, `exit_code=0`, `hle_calls=3769`, `wall=147.12ms`).

### 4. `libsdl-org/SDL` `release-3.4.22` (Zlib, C multimedia/windowing library)
- `SDL3.dll`: loaded cleanly standalone (`exit_code=0`, `360/360` imports, `9,760` SEH entries, `4,870` relocs, `unresolved=0`, `wall=104.05ms`).

### 5. `rqlite/rqlite` `v10.10.2` (MIT, Go + C SQLite Raft DB)
- `rqlite.exe -v`: printed `Version 10, commit unknown, built on unknown` (`exit_code=0`, `48/48` imports, `hle_calls=459`, `wall=470.13ms`).
- `rqlited.exe -version`: printed `rqlited v10.10.2 windows amd64 go1.27.4 sqlite3.55.0` (`exit_code=0`, `147/147` imports, `187,190` relocs, `36,072` SEH entries, `hle_calls=646`, `wall=527.75ms`).

### 6. `dolthub/dolt` `v2.9.1` (Apache-2.0, Go Git-for-data SQL DB)
- `dolt.exe version`: printed `dolt version 2.9.1` (`exit_code=0`, `166/166` imports, `459,496` relocs, `92,209` SEH entries, `hle_calls=3790`, `wall=1779.64ms`).

### 7. `traefik/traefik` `v3.8.3` (MIT, Go reverse proxy)
- `traefik.exe version`: printed `Version: 3.8.3`, `Codename: salers`, `Go version: go1.27.5` (`exit_code=0`, `219` MB PE64, `51/51` imports, `985,470` relocs, `199,908` SEH entries, `hle_calls=2435`, `wall=2374.67ms`).

### 8. `fluxcd/flux2` `v2.10.2` (Apache-2.0, Go GitOps CLI)
- `flux.exe --version`: printed `flux version 2.10.2` (`exit_code=0`, `50/50` imports, `370,834` relocs, `76,877` SEH entries, `hle_calls=2718`, `wall=1070.09ms`).

### 9. `charmbracelet/vhs` `v2.0.1` (MIT, Go terminal recorder)
- `vhs.exe --version`: printed `vhs version v2.0.1 (7952ba1)` (`exit_code=0`, `48/48` imports, `hle_calls=1272`, `wall=225.83ms`).
- `vhs.exe validate demo.tape`: parsed and validated `.tape` script from disk (`exit_code=0`, `hle_calls=1432`, `wall=437.95ms`).

### 10. `charmbracelet/freeze` `v0.2.2` (MIT, Go code screenshot generator)
- `freeze.exe --version`: printed `freeze version v0.2.2 (80921ba)` (`exit_code=0`, `46/46` imports, `hle_calls=1083`, `wall=183.70ms`). See follow-up note below on `--language go -o hello.svg hello.go`.

### 11. `magefile/mage` `v1.17.2` (Apache-2.0, Go build tool)
- `mage.exe -version`: printed `Mage Build Tool v1.17.2` (`exit_code=0`, `46/46` imports, `hle_calls=383`, `wall=161.94ms`).

### 12. `reviewdog/reviewdog` `v0.21.3` (MIT, Go code review runner)
- `reviewdog.exe -version`: printed `0.21.3` (`exit_code=0`, `48/48` imports, `hle_calls=468`, `wall=224.31ms`).

## Follow-Up Findings Outside `win64_os_ext/`

1. **`vklTestsCPU.exe "Alignment"`:** Lists all 47 tests cleanly (`8,471` HLE calls, `0` errors), then faults on a read at `0x4` inside `vklTestsCPU.exe+0x65e1` during test execution (`6,477` HLE calls).
2. **`freeze.exe --language go -o hello.svg hello.go`:** Exited `1` with `ERROR No input / check --lines is within bounds` (consistent with the known Entry #797 `hle_get_console_mode` regular-file read issue in `crates/al-runtime/src/linux64_exec.rs`).
3. **`OpenConsole.exe` (`microsoft/terminal` `v1.25.3551.0`):** All 3 missing startup imports are now implemented (`hle_errors=0`); exits `0xd000003a` when launched standalone without an attached parent console pipe (`--help` or `--headless`).
4. **`rguilayout.exe` (`raysan5/rguilayout` `4.0`):** All `219/219` imports resolve (`unresolved=0`); times out (>15s) inside its interactive OpenGL loop under `--no-gpu`.
5. **`dx11_adapter.exe --list-adapters`:** Exited `0` in `45.17ms` with `live_com_leaked=1` (minor COM release audit item).

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly outside the repo (`/tmp/al_batch28/` symlinked to `/mnt/d/AnotherLayer-cache/tmp-batch28/`, never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `openvkl.zip` | 22,638,628 | `1a6a47c8bf539c917c77be03d90c86ebac2dfd61125080d0d4a9a357bbb145ed` | `https://github.com/RenderKit/openvkl/releases/download/v2.0.2/openvkl-2.0.2.x86_64.windows.zip` (Apache-2.0) |
| `rga.zip` | 268,730,129 | `000adcc6a43409d94fb2e6716dde8e320d6ebe1fc9695afbec6f684003fc3381` | `https://github.com/GPUOpen-Tools/radeon_gpu_analyzer/releases/download/2.15.1/rga-windows-x64-2.15.1.zip` (MIT CLI; Qt6 GUI excluded) |
| `otfcc.zip` | 629,122 | `9f16afc1bae978ee8ba0566cf1b9cbf11c50cea87b5a648c47864716e4075fa0` | `https://github.com/caryll/otfcc/releases/download/v0.10.4/otfcc-win64-0.10.4.zip` (Apache-2.0) |
| `sdl3.zip` | 1,168,379 | `274a51d063f1e66dc4a529af80e52e5f9de382be3f045b84f0560d76b277f417` | `https://github.com/libsdl-org/SDL/releases/download/release-3.4.22/SDL3-3.4.22-win32-x64.zip` (Zlib) |
| `rqlite.zip` | 16,016,081 | `e6baca0cfe214a9c00d7bb149f7746dc594672eee713137eb1ce3e59d1b72b01` | `https://github.com/rqlite/rqlite/releases/download/v10.10.2/rqlite-v10.10.2-win64.zip` (MIT) |
| `dolt.zip` | 40,784,251 | `bd4eda2b2cbef0f07ab1387ebf41f878f1063068613980fa9dc52ccd9eae7f00` | `https://github.com/dolthub/dolt/releases/download/v2.9.1/dolt-windows-amd64.zip` (Apache-2.0) |
| `traefik.zip` | 60,972,915 | `2f364fbc860e38cecf189fae82c4fb52ba324330490241816267e93226a81d82` | `https://github.com/traefik/traefik/releases/download/v3.8.3/traefik_v3.8.3_windows_amd64.zip` (MIT) |
| `flux.zip` | 26,880,143 | `8e2fdf1fa83045fc0fda14ea0cbb22f335c56ef42713c147b45ee8e76817775f` | `https://github.com/fluxcd/flux2/releases/download/v2.10.2/flux_2.10.2_windows_amd64.zip` (Apache-2.0) |
| `vhs.zip` | 7,240,257 | `b2177702508861425704e7ee8d1bc815f6f4dbd98267030ad06fa0491cedd077` | `https://github.com/charmbracelet/vhs/releases/download/v2.0.1/vhs_2.0.1_Windows_x86_64.zip` (MIT) |
| `freeze.zip` | 5,598,353 | `971fc4b83ca797835505929620012db39a9c5aa849dccca369e852575fb1d344` | `https://github.com/charmbracelet/freeze/releases/download/v0.2.2/freeze_0.2.2_Windows_x86_64.zip` (MIT) |
| `mage.zip` | 1,929,211 | `970bc6efa76d6dc7285098a7033f4e6c83c18dc02f80548ae8de8dc5586e0445` | `https://github.com/magefile/mage/releases/download/v1.17.2/mage_1.17.2_Windows-64bit.zip` (Apache-2.0) |
| `reviewdog.tar.gz` | 5,209,584 | `055ef6db0cbe744a118fc67e6f5927cbe1f2e7b4d60ab2a68934d8492ff1569a` | `https://github.com/reviewdog/reviewdog/releases/download/v0.21.3/reviewdog_0.21.3_Windows_x86_64.tar.gz` (MIT) |
| `winterminal.zip` (audit) | 12,129,669 | `46ec9ce3b2a5ab413bd16136302b8213fd56a2ea7d5f94a9f6a3866ff31ede52` | `https://github.com/microsoft/terminal/releases/download/v1.25.3551.0/Microsoft.WindowsTerminal_1.25.3551.0_x64.zip` (MIT) |
| `rguilayout.zip` (audit) | 403,887 | `b8f78c4e713f745846e7bcfe49600210ac72d6116e4eddfc26de44909b9762ce` | `https://github.com/raysan5/rguilayout/releases/download/4.0/rguilayout_v4.0_win_x64.zip` (Zlib) |
| `ospray.zip` (excluded: Intel binary EULA) | 131,773,535 | `4347890fad2243c84056a4c1449e2c48f0d99d4cdae18f6649612f367018aeba` | `https://github.com/RenderKit/ospray/releases/download/v3.2.0/ospray-3.2.0.x86_64.windows.zip` (Intel Binary EULA) |

### Key Extracted Binaries and Verified Outputs

- `vklMinimal_01.exe` (`36,400` B): `729bb2abf30fb857b22bb5009ac924a317b1c5f85e681e29c8edfbed73e6d2fa`
- `vklExamplesCPU.exe` (`1,886,768` B): `a9248b8727e3859e6f98359b7c674104636b74848c07ea063a2e645378d6dccc`
- `vklTestsCPU.exe` (`1,586,224` B): `6bc188f579d72b83ceff19783cfeddcbb1a94d8db192c6b583bc5327f25f21e6`
- `openvkl.dll` (`225,840` B): `b0394fbb09e3785c3936bf04554db6db9c15e704331c31923ebca37d15749925`
- `rkcommon.dll` (`145,968` B): `134fd36b56421533784eb6fe8e4ef36dfdd38a623e0e2794549419aa0012aa87`
- `amdllpc.exe` (`84,692,744` B): `757f280cd26095fde71ec4e40e8d6ddb7f54efdf1bbecf0784c980ba56d93369`
- `amdgpu-dis.exe` (`18,021,640` B): `6ba3577a7e742382b6181bc48cf8c992c168a60573740ce2930402afd3807a8a`
- `glc.exe` (`45,828,360` B): `6afbb57bb6b616ab8fa26f42316500aa7f214bd7b0783e1485d498c96debe22c`
- `dx12_backend.exe` (`468,888` B): `9533f98fa2b8ff2cb2eea80a2d37667549e763eb60f721bfc31fc05ec10733b7`
- `dxc.exe` (`1,236,000` B): `ae4bf100b8c64ab03cdc0ee5996d5f212e96c59d6d37340359342d714ac6c004`
- `dxcompiler.dll` (`17,986,592` B): `f79943b02f73b621421b58a569fd6ee120d0023fb6bfa23844ecad6b00d6a295`
- `dxil.dll` (`1,508,896` B): `62736e99aa534a942873f92b881a71b2cb6ad62b8d7481ea7a8ad8e9888a8056`
- `OpenConsole.exe` (`1,090,872` B): `2e5cc8d417a065b55815b5ad8e9ade134a7fe6f964025f4ca7a81f32fd67d952`
- `wt.exe` (`141,624` B): `310179e7949cde35a2f7bff09d1db362f57a877f1b7be58038a28aaac647e7e8`
- `rguilayout.exe` (`1,033,728` B): `0ad9d60a2a00da2c9f4ec2886bad8d171e10a801bcf5d178c3da98127d3ea2e9`
- `otfccbuild.exe` (`763,904` B): `cb63d5c191710622277a519ddb153202b16d02d055af73c8d800040fbea96845`
- `otfccdump.exe` (`744,960` B): `9698a3724c4a7e0aec7bb8aa27c12aba116bf14d43aa37404a71a41db90bc284`
- `SDL3.dll` (`2,876,416` B): `6cffcf8abea2d0368ac7685e1e9bdf02a4f8d02bc33f623801f5898de70c9aa1`
- `rqlite.exe` (`8,496,128` B): `71278d5a993a498079ef1b3eba628e6cba1f4b73239bd066b39b479843c23755`
- `rqlited.exe` (`38,643,200` B): `b5fd7099c03f4b23b7d87b1a62387e639ac067f72cf6daec46d89d9606644721`
- `dolt.exe` (`130,090,496` B): `deafdb5c65ec60dee7ff1cef3b30a12e20ce87747b201d7d173f8e49db537616`
- `traefik.exe` (`219,070,464` B): `e5f0af7705065cdde1cd76090dd826f0dde602a6b41f9bf129415cdf7682a5c9`
- `flux.exe` (`83,988,480` B): `15e223525eedf0954b1ee3683704f31a2dc04cf203be07872ad8a5ed77d6cf9f`
- `vhs.exe` (`19,979,264` B): `c39848f57eb56dbc2aa1ef5fc7bc4cf730476f8e0c642f9cc7e876bc12843118`
- `freeze.exe` (`14,571,008` B): `81cf505040e813841cea87beff6c0d446b3c225031db2bdc6abddd3a84da5a45`
- `mage.exe` (`4,615,168` B): `f890f0e24921c02b3956cb50ac6e444cea99ca10a5c272e78a86ac0372451de9`
- `reviewdog.exe` (`13,846,016` B): `d2d691483347e6af1c3a02c23649c3a463e1e136a6b729bb5cb45af6d28221e0`
- `work/tri.dxil` (`2,824` B): `f3329793a4bd18393271e7e441098f1f82475b3be03e3c8b81114cd3cbaf34a7`
- `work/mini.ttf` (`628` B): `810ce634a94d5844150b764cf796dd41c1f184c04454c9f667c9dbaf2deed269`
- `work/mini_roundtrip.otd` (`2,189` B): `e58ebac58fdf3aa3b46fa37f4dbe4d7aa5973c33b2ad2cb508b7f5c5b9d3d720`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib -j 6 -- -D warnings`: passed (`0` code warnings; `--all-targets` fails only in untouched `al-evdev-probe` due to a `1.98.1` Windows GNU sysroot metadata-stub error on `hashbrown`/`test`).
  - `cargo test -p al-hle --lib human_cpp_batch28 -j 6`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/home/androtim/al-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --all-targets -j 6 -- -D warnings`: passed (`0` warnings; `51.10s`).
  - `cargo test -p al-hle --lib human_cpp_batch28 -j 6`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 6 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 6`: passed (`57.03s`).
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-842`: passed (`1894` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-842`: passed (`48` progress/trace files validated).
