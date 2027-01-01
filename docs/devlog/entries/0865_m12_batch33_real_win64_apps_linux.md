# Entry #865: M12 Batch 33 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry865-m12-batch33-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **20 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch33.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`, with a small `find_sym_module` accessor on `GodotBatch2State` in `crates/al-hle/src/win64_os_ext/godot_batch2.rs`), unlocking 100% Linux HLE import coverage for five major C/C++/Go applications (`godotengine/godot` console wrapper, `microsoft/DirectXTK` `XWBTool.exe`, `clangd/clangd` `23.1.0`, `LuaLS/lua-language-server` `3.19.4`, and `microsoft/typescript-go` TypeScript `7.0.2`), plus all OS imports of `crystal-lang/crystal` `1.22.3` (`crystal.exe` / `shards.exe`).

It live-verifies **18 strictly permissive (MIT / Apache-2.0 / Zlib / ISC / Unlicense)** official, unmodified Windows x64 open-source releases (zero overlap with Batches 1-32, unpacked strictly in `/tmp/m12_batch33/` inside WSL and deleted after verification, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), all reporting `exit_code=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `godotengine/godot` `4.8-stable` (MIT, C++ 3D/2D engine, `159.7 MB`): real headless GDScript execution (`GODOT_CALC=42`)
2. `microsoft/DirectXTK` `dec2026` (MIT, C++ DirectX audio wavebank tool `XWBTool.exe`): **unlocked `149/158` -> `158/158`**, packed 44.1 kHz PCM `tone.wav` into valid `WBND` `tone.xwb` (`8,972` B)
3. `clangd/clangd` `23.1.0` (Apache-2.0, C++/LLVM language server, `51.9 MB`): **unlocked `252/253` -> `253/253`**, real `--check=sample.cpp` AST/preamble/inlay-hints/semantic highlighting (`0 errors`)
4. `google/perfetto` `v60.0` (Apache-2.0, C++ trace processor/profiler): all 3 binaries (`trace_processor_shell.exe`, `perfetto.exe`, `traceconv.exe`) exited `0`
5. `raysan5/rFXGen` `5.0` (Zlib, C/raylib/OpenGL sound FX GUI tool `rfxgen.exe`): `-h` and WAV audio processing writing valid `RIFF`/`WAVE` `sfx_out.wav` (`8,864` B)
6. `microsoft/typescript-go` `typescript/v7.0.2` (Apache-2.0, Go native TypeScript 7 compiler `tsc.exe`): **unlocked by `BCryptGetFipsAlgorithmMode`**, compiled `hello.ts` into `hello.js` (`60` B)
7. `boyter/scc` `v4.1.0` (MIT, Go code counter `scc.exe`): real multi-language JSON line-of-code count
8. `kopia/kopia` `v0.23.1` (Apache-2.0, Go encrypted backup CLI `kopia.exe`, `53.1 MB`)
9. `direnv/direnv` `v2.38.2` (MIT, Go environment switcher `direnv.windows-amd64.exe`)
10. `boa-dev/boa` `v0.22` (MIT, Rust ECMAScript JS engine, `35.1 MB`): real JS execution (`BOA_SUM=21`)
11. `facebook/pyrefly` `1.5.3` (MIT, Meta Python type checker `pyrefly.exe`, `35.3 MB`): real `check sample.py` (`0 errors`)
12. `starship/starship` `v1.28.1` (ISC, cross-shell prompt `starship.exe`): real `init bash` output
13. `sharkdp/hexyl` `v0.17.0` (Apache-2.0, hex viewer `hexyl.exe`): real binary hex dump of `magic.bin`
14. `bootandy/dust` `v1.2.8` (Apache-2.0, disk usage analyzer `dust.exe`): real directory tree breakdown
15. `ClementTsang/bottom` `0.16.1` (MIT, MinGW-GNU system monitor `btm.exe`)
16. `watchexec/watchexec` `v2.10.0` (Apache-2.0, file watcher `watchexec.exe`)
17. `ducaale/xh` `v0.26.4` (MIT, HTTP client `xh.exe`): real offline HTTP/1.1 POST JSON request rendering
18. `BurntSushi/xsv` `0.13.0` (Unlicense, CSV toolkit `xsv.exe`): real `stats` and reverse numeric `sort`

Two additional applications reached full OS import coverage after Batch 33 wiring (`LuaLS/lua-language-server` `3.19.4` at `365/365` and `crystal-lang/crystal` `1.22.3` / `shards.exe` OS imports) and surfaced concrete runtime follow-up notes documented below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch33.rs`)

Implemented **20 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`shell32.dll` / `shlwapi.dll` (1 export, unlocks `godotengine/godot` console wrapper `67/68` -> `68/68`):**
  - `StrRStrIW`: reverse ASCII case-insensitive wide substring search honoring optional `pszLast` upper bound and capping scan length at `65,536` UTF-16 code units.
- **`ole32.dll` (1 export, unlocks `clangd/clangd` `23.1.0` `252/253` -> `253/253`):**
  - `OleRun`: returns `E_INVALIDARG` on null and `S_OK` on non-null pointers.
- **`ntdll.dll` (1 export, unblocks `LuaLS/lua-language-server` `3.19.4`):**
  - `NtSetTimerResolution`: clamps requested 100-ns resolution to `[5000, 156250]`, updates atomic state when `SetResolution != 0`, and writes `CurrentResolution`.
- **`vcruntime140.dll` (1 export, unblocks `LuaLS/lua-language-server` `3.19.4`):**
  - `__C_specific_handler_noexcept`: conservative `ExceptionContinueSearch` (`1`) unwind handler matching the MSVC x64 SEH contract.
- **`dbghelp.dll` (1 export, unblocks `crystal-lang/crystal` `1.22.3` / `shards.exe`):**
  - `SymGetModuleInfoW64`: reuses `GodotBatch2State::find_sym_module` and fills `IMAGEHLP_MODULEW64` (validating `SizeOfStruct >= 1124`) with UTF-16 `ModuleName`, `ImageName`, and `LoadedImageName`.
- **`ucrtbase.dll` / `msvcrt.dll` (1 export, unblocks `crystal-lang/crystal` `shards.exe`):**
  - `_wexecvp`: sandboxed rejection returning `-1` with `ERROR_FILE_NOT_FOUND` (disallows host process replacement).
- **`bcrypt.dll` (1 export, unlocks `microsoft/typescript-go` `typescript/v7.0.2`):**
  - `BCryptGetFipsAlgorithmMode`: reports FIPS mode disabled (`0`) with `NTSTATUS_SUCCESS`, resolving Go crypto initialization panic.
- **`ws2_32.dll` / `wsock32.dll` (3 exports, unlocks `crystal-lang/crystal` `1.22.3` Winsock imports):**
  - `FreeAddrInfoExW`, `GetAddrInfoExW` (offline sandbox returns `WSAHOST_NOT_FOUND` and clears `*ppResult`), and `GetAddrInfoExOverlappedResult`.
- **`msvcp140.dll` (10 exports, unlocks `DirectXTK/XWBTool.exe` `149/158` -> `158/158` and `LuaLS/lua-language-server` `362/365` -> `365/365`):**
  - `?_Getlconv@_Locinfo@std@@QEBAPEBUlconv@@XZ`: returns a static 152-byte MSVC UCRT x64 `"C"` locale `struct lconv` (including `_W_*` wide pointers and `i8::MAX` numeric fields).
  - `?_Gndec@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ`
  - `?_Gninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ`
  - `?eback@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`
  - `?egptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`
  - `?epptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`
  - `?gptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`
  - `?pptr@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`
  - `?rdbuf@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBAPEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@2@XZ`
  - `?setg@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W00@Z`

## Live-Verified Batch 33 Applications and Functional Outputs

All runs used `/home/androtim/al-cache/target-slot2-wsl/debug/al-run --exec <exe> --no-gpu` and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `godotengine/godot` `4.8-stable` (MIT, C++ 3D/2D engine)
- `Godot_v4.8-stable_win64.exe --version`: printed `4.8.stable.official.6b1d9928d` (`exit_code=0`, `725/725` imports, `356,478` relocs, `220,018` SEH entries, `hle_calls=115,030`, `wall=2,081.78ms`).
- **Functional GDScript:** `Godot_v4.8-stable_win64.exe --headless --quit -s hello.gd` booted the engine, ran `SceneTree::_init()`, printed `GODOT_CALC=42`, and exited cleanly (`exit_code=0`, `hle_calls=3,029,758`, `wall=12,290.29ms`).
- Companion `Godot_v4.8-stable_win64_console.exe`: import coverage moved from `67/68` (`SHELL32.dll!StrRStrIW`) to `68/68` (`unresolved=0`).

### 2. `microsoft/DirectXTK` `dec2026` (MIT, C++ DirectX audio wavebank tool)
- **Unlocked by Batch 33:** import coverage moved from `149/158` (`9` unresolved wide streambuf/ios exports) to `158/158` (`unresolved=0`).
- `XWBTool.exe --help`: printed full CLI usage (`exit_code=0`, `hle_calls=35`, `wall=34.08ms`).
- **Functional wavebank packing:** `XWBTool.exe -y -o tone.xwb tone.wav` read `tone.wav` (`PCM 1 channels, 16-bit, 44100 Hz`), wrote compact in-memory wavebank `tone.xwb` (`8,972` B, valid magic `WBND`, SHA-256 `e8c53a55dc68d30a0891b12bca525bfc171838973a5d69a1d01deaa0b85bf24e`, `exit_code=0`, `hle_calls=83`, `wall=32.87ms`).

### 3. `clangd/clangd` `23.1.0` (Apache-2.0, C++/LLVM language server)
- **Unlocked by Batch 33:** import coverage moved from `252/253` (`ole32.dll!OleRun`) to `253/253` (`unresolved=0`).
- `clangd.exe --version`: printed `clangd version 23.1.0` (`exit_code=0`, `164,320` relocs, `120,183` SEH entries, `hle_calls=3,583`, `wall=650.41ms`).
- **Functional C++ analysis:** `clangd.exe --check=sample.cpp` built the preamble (`269,036` B), indexed headers, built the AST, generated inlay hints and semantic highlighting, tested features at each token, and printed `All checks completed, 0 errors` (`exit_code=0`).

### 4. `google/perfetto` `v60.0` (Apache-2.0, C++ trace processor and profiler)
- `trace_processor_shell.exe --version`: printed `Perfetto v60.0-94182a3dc` / `Trace Processor RPC API version: 14` (`exit_code=0`, `199/199` imports, `hle_calls=1,638`, `wall=210.87ms`).
- `perfetto.exe --version`: printed `Perfetto v60.0-94182a3dc` (`exit_code=0`, `147/147` imports, `hle_calls=176`, `wall=42.79ms`).
- `traceconv.exe --help`: printed full usage (`exit_code=0`, `199/199` imports, `hle_calls=1,636`, `wall=255.19ms`).

### 5. `raysan5/rFXGen` `5.0` (Zlib, C/raylib/OpenGL sound FX GUI tool)
- `rfxgen.exe -h`: printed full CLI sound-generation usage (`exit_code=0`, `225/225` imports, `hle_calls=64`, `wall=46.24ms`).
- **Functional audio processing:** `rfxgen.exe --input tone.wav --output sfx_out.wav --format 44100,16,1` emitted valid `RIFF`/`WAVE` `sfx_out.wav` (`8,864` B, SHA-256 `9d780823d7558ded35576d56ba576cf1c5542c732ce80a9ce962507d0a1f6e53`, `exit_code=0`, `hle_calls=105`, `wall=48.69ms`).

### 6. `microsoft/typescript-go` `typescript/v7.0.2` (Apache-2.0, Go native TypeScript 7 compiler)
- **Unlocked by Batch 33:** previously panicked in `crypto/internal/backend/fips140.init` awaiting `bcrypt.dll!BCryptGetFipsAlgorithmMode`.
- `tsc.exe --version`: printed `Version 7.0.2` (`exit_code=0`, `53/53` imports, `108,236` relocs, `hle_calls=424`, `wall=279.78ms`).
- **Functional TypeScript compilation:** `tsc.exe hello.ts --outDir ts_out --target es2022` stripped `interface Vec2` and type annotations and emitted `hello.js` (`60` B, `export function dot(a, b) { return a.x * b.x + a.y * b.y; }`, SHA-256 `dbfd3f1df4e8e307b80e9586582140576fde1618fbac973a15ca4f214e7838e9`, `exit_code=0`, `hle_calls=6,629`, `wall=573.21ms`).

### 7. `boyter/scc` `v4.1.0` (MIT, Go code counter)
- `scc.exe --version`: printed `scc version 4.1.0` (`exit_code=0`, `48/48` imports, `hle_calls=871`, `wall=231.26ms`).
- **Functional JSON count:** `scc.exe --format json src_proj` emitted exact counts for C++ (`1` code, `1` comment), Rust (`3` code), and TypeScript (`1` code) (`exit_code=0`, `hle_calls=914`, `wall=217.00ms`).

### 8. `kopia/kopia` `v0.23.1` (Apache-2.0, Go encrypted backup CLI)
- `kopia.exe --version`: printed `0.23.1 build: 72ec08fd8edb86c67ed27099bf1b955e1f308ffa from: kopia/kopia` (`exit_code=0`, `48/48` imports, `259,428` relocs, `hle_calls=1,196`, `wall=509.79ms`).
- `kopia.exe --help`: printed full command list (`exit_code=0`, `hle_calls=2,010`, `wall=513.83ms`).

### 9. `direnv/direnv` `v2.38.2` (MIT, Go environment switcher)
- `direnv.windows-amd64.exe version`: printed `2.38.2` (`exit_code=0`, `48/48` imports, `hle_calls=306`, `wall=142.08ms`).
- Note: `hook bash` exited `1` reporting the expected absence of a configuration directory (`direnv: error couldn't find a configuration directory for direnv`).

### 10. `boa-dev/boa` `v0.22` (MIT, Rust ECMAScript JS engine)
- `boa-x86_64-pc-windows-msvc.exe --version`: printed `boa 0.22.0` (`exit_code=0`, `230/230` imports, `hle_calls=88`, `wall=329.39ms`).
- **Functional JS execution:** `boa-x86_64-pc-windows-msvc.exe calc.js` evaluated `[1,2,3,4,5,6].reduce(...)` and printed `BOA_SUM=21` (`exit_code=0`, `hle_calls=292`, `wall=324.36ms`).

### 11. `facebook/pyrefly` `1.5.3` (MIT, Meta Python type checker)
- `pyrefly.exe --version`: printed `pyrefly 1.5.3` (`exit_code=0`, `195/195` imports, `hle_calls=191`, `wall=466.04ms`).
- **Functional Python typecheck:** `pyrefly.exe check sample.py` typechecked `sample.py` with preset `basic` and printed `INFO 0 errors` (`exit_code=0`, `hle_calls=5,955`, `wall=596.48ms`).

### 12. `starship/starship` `v1.28.1` (ISC, cross-shell prompt)
- `starship.exe --version`: printed `tag:v1.28.1` (`exit_code=0`, `195/195` imports, `hle_calls=1,848`, `wall=259.31ms`).
- **Functional shell init:** `starship.exe init bash` emitted valid bash init command (`exit_code=0`, `hle_calls=2,253`, `wall=299.53ms`).

### 13. `sharkdp/hexyl` `v0.17.0` (Apache-2.0, hex viewer)
- `hexyl.exe --version`: printed `hexyl 0.17.0` (`exit_code=0`, `96/96` imports, `hle_calls=594`, `wall=45.28ms`).
- **Functional hex dump:** `hexyl.exe --color=never magic.bin` dumped all 32 bytes cleanly starting with `7f 45 4c 46` (`exit_code=0`, `hle_calls=4,472`, `wall=69.24ms`).

### 14. `bootandy/dust` `v1.2.8` (Apache-2.0, disk usage analyzer)
- `dust.exe --version`: printed `Dust 1.2.8` (`exit_code=0`, `116/116` imports, `hle_calls=994`, `wall=71.60ms`).
- **Functional tree analysis:** `dust.exe -n 10 --no-colors src_proj` rendered accurate byte counts and percentages (`exit_code=0`, `hle_calls=6,106`, `wall=112.19ms`).

### 15. `ClementTsang/bottom` `0.16.1` (MIT, MinGW-GNU system monitor)
- `btm.exe --version`: printed `bottom 0.16.1` (`exit_code=0`, `238/238` imports, `hle_calls=1,369`, `wall=104.07ms`).
- `btm.exe --help`: printed full CLI usage (`exit_code=0`, `hle_calls=6,679`, `wall=112.86ms`).

### 16. `watchexec/watchexec` `v2.10.0` (Apache-2.0, file watcher)
- `watchexec.exe --version`: printed `release: 2.10.0` (`exit_code=0`, `213/213` imports, `hle_calls=2,734`, `wall=202.32ms`).
- `watchexec.exe --help`: printed full CLI usage (`exit_code=0`, `hle_calls=11,453`, `wall=239.03ms`).

### 17. `ducaale/xh` `v0.26.4` (MIT, HTTP client)
- `xh.exe --version`: printed `xh 0.26.4` (`+native-tls +rustls`, `exit_code=0`, `193/193` imports, `hle_calls=3,249`, `wall=173.28ms`).
- **Functional offline HTTP formatting:** `xh.exe --ignore-stdin --offline --print=HB POST https://example.invalid/api hello=world` emitted a complete `POST /api HTTP/1.1` request with `Content-Length: 17` and `{"hello":"world"}` (`exit_code=0`, `hle_calls=9,327`, `wall=212.45ms`).

### 18. `BurntSushi/xsv` `0.13.0` (Unlicense, CSV toolkit)
- `xsv.exe --version`: printed `0.13.0` (`exit_code=0`, `89/89` imports, `hle_calls=16,770`, `wall=105.13ms`).
- **Functional CSV analytics:** `xsv.exe stats data.csv` computed exact `score` statistics (`sum=84`, `min=7`, `max=42`, `mean=21`, `stddev=13.910427743243556`, `exit_code=0`, `hle_calls=24,079`, `wall=165.80ms`), and `xsv.exe sort -R -N -s score data.csv` sorted rows descending (`beta=42`, `gamma=25`, `alpha=10`, `delta=7`, `exit_code=0`, `hle_calls=22,358`, `wall=144.09ms`).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`LuaLS/lua-language-server` `3.19.4` (`365/365` imports, `unresolved=0`):** Unlocked all 3 missing imports (`?_Getlconv`, `NtSetTimerResolution`, `__C_specific_handler_noexcept`) and executed `1,310` HLE calls (`hle_errors=0`) into Lua bootstrap before exiting `1` with `(main.lua):56: attempt to concatenate a nil value (local 'root')`.
2. **`crystal-lang/crystal` `1.22.3` (`crystal.exe` and `shards.exe`):** Unlocked all OS imports (`SymGetModuleInfoW64`, `_wexecvp`, `FreeAddrInfoExW`, `GetAddrInfoExW`, `GetAddrInfoExOverlappedResult`) so side-by-side DLLs (`LLVM-C.dll`, `gc.dll`, `iconv-2.dll`, `pcre2-8.dll`, `yaml.dll`) load at runtime; both binaries now fault inside Boehm GC initialization (`gc.dll+0xe5c0`, `0xc0000005` read).
3. **`godotengine/godot` `Godot_v4.8-stable_win64_console.exe` (`68/68` imports, `unresolved=0`):** Timed out awaiting child GUI process coordination on `--version`, whereas `Godot_v4.8-stable_win64.exe` ran both `--version` and headless GDScript directly with `exit_code=0`.
4. **`google/perfetto` `trace_processor_shell.exe`:** Passing `-Q` or `-q q.sql` printed help and exited `1` because `perfetto v60.0` switched to subcommands (`query`).

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly in `/tmp/m12_batch33/` inside WSL and were removed completely after capturing verified results (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `Godot_v4.8-stable_win64.exe.zip` | 70,001,334 | `a7e86c1dcbf8a1846f5f26c3d35a2bdd222459b5fc74c52f13f4422941e38001` | MIT |
| `XWBTool.exe` | 127,792 | `585244dd17e56a55a679a709b5a5f2978bac84883628e27a3def461e8d3ba35b` | MIT |
| `clangd-windows-23.1.0.zip` | 29,690,805 | `23412a240756a162e7b98a282f6e162a23a88db5ce16a0cbc4fef7253768c810` | Apache-2.0 |
| `perfetto-windows-amd64.zip` | 95,371,529 | `4c9d4e3180da2c6306d4e877ae55ff03877289724ba2f7bb0e87d07a74a8f177` | Apache-2.0 |
| `lua-language-server-3.19.4-win32-x64.zip` | 4,504,607 | `2e4c5e5bf7c0efc88af194c16e5defe2bda684ed9c26bdcdfeb8408ca889e95c` | MIT |
| `rfxgen_v5.0_win_x64.zip` | 582,503 | `e634162b460fc7b6f893505842cce316812af2e9f8e7f570814a4a6e9b5cd28f` | Zlib |
| `typescript-win32-x64.tgz` | 9,776,626 | `61fc4e141d2bc687db580e71bbfa63b9c209f0310645d82ca1b457eb3a24fd19` | Apache-2.0 |
| `scc_Windows_x86_64.zip` | 7,244,303 | `4a433984f45ff29c94eeb3af6db5b511c58f5bf74063dccedafcbf473cb8ff31` | MIT |
| `kopia-0.23.1-windows-x64.zip` | 16,894,596 | `f0369d9657dbe47a1b8b6ff4e308c5958a4813b405d4e32ae9d81b3f2b3d8251` | Apache-2.0 |
| `direnv.windows-amd64.exe` | 8,831,488 | `62a6a16a3473b8e03c2cdc4e2099655bd4284f6da92122b96d78cdce724d4064` | MIT |
| `crystal-1.22.3-windows-x86_64-msvc-unsupported.zip` | 55,123,279 | `23342bbff1c60ec3cf4e2ffb0111fb842d5de71a0d7706f8df62985d709b7b78` | Apache-2.0 |
| `boa-x86_64-pc-windows-msvc.exe` | 35,119,616 | `aa2ad32bc334827a7d956a52b261e185323863ac7f4093c62af27378a7b79c79` | MIT |
| `pyrefly-windows-x86_64.zip` | 15,938,732 | `79500236ecce3e7100c6a5aa17a657f97e584b02393edce4b7d4a502f9692d85` | MIT |
| `starship-x86_64-pc-windows-msvc.zip` | 5,464,282 | `902e7e321b0021e88a27d4faabd0d04798346a18721b857f139ef62e2d532601` | ISC |
| `hexyl-v0.17.0-x86_64-pc-windows-msvc.zip` | 430,403 | `ab5c3442cff63f585553d4fce330eaa1ef1bd2584643f1a0e29ab7c13fc9566d` | Apache-2.0 |
| `dust-v1.2.8-x86_64-pc-windows-msvc.zip` | 1,098,572 | `adfbdab0765c72e5e3a8c43ae9e92f4076cdb30c6364b68817301fb85fe44ecd` | Apache-2.0 |
| `bottom_x86_64-pc-windows-gnu.zip` | 1,968,429 | `fdb162e98ead2dea575fd6af3bfc6e86d7827b9fda0d657cc51dafa9b63778d3` | MIT |
| `watchexec-2.10.0-x86_64-pc-windows-msvc.zip` | 3,986,150 | `a76a5823c06197e0703d4f72e912e20e77ddff8968b9a9cb26c16dff4679c3aa` | Apache-2.0 |
| `xh-v0.26.4-x86_64-pc-windows-msvc.zip` | 4,408,915 | `9b2e46097c61f364b25049642638009f9fc7bde6e1bab7e48bf42cfbd57fe6cf` | MIT |
| `xsv-0.13.0-x86_64-pc-windows-msvc.zip` | 792,499 | `3e319c08456031a9683c19c998ac9f61756a2e456413db17c8e6819b17818a1a` | Unlicense |

### Key Extracted Binaries and Verified Functional Outputs

- `godot/Godot_v4.8-stable_win64.exe` (`159,709,848` B): `8c7728414c31641c0ce9411dc0e00f2f06915890d7fbf94e63b6592379ee491c`
- `godot/Godot_v4.8-stable_win64_console.exe` (`205,672` B): `ed6b4ff9746751385a42427bc2000307002a220d3672a9aed9c0fea44669527e`
- `directxtk_xwb/XWBTool.exe` (`127,792` B): `585244dd17e56a55a679a709b5a5f2978bac84883628e27a3def461e8d3ba35b`
- `clangd/clangd_23.1.0/bin/clangd.exe` (`51,872,768` B): `dbd52c13d21ef9d284f4f0627efe76c81adf2fe0998f230127f554a54fc9dde7`
- `perfetto/windows-amd64/trace_processor_shell.exe` (`16,110,080` B): `3227674c9abb7338a6e2480dc887b09bb0d9dc8fd7a4ec840c8684e747327f4e`
- `perfetto/windows-amd64/perfetto.exe` (`1,070,592` B): `0df89485ab94c6eda3a949bba8fd0ae0605e6e3395d8fcfa9056b49202575a8a`
- `perfetto/windows-amd64/traceconv.exe` (`16,110,080` B): `b8b5edddab64e2af7f1ef913507cae06e531cb65968d6e2ef7f09dc2f5034e05`
- `luals/bin/lua-language-server.exe` (`1,433,088` B): `fbb3c717ddf97201451c8a3cb3745ee99d429592e1e97ea797fbd3dd58935be8`
- `rfxgen/rfxgen_v5.0_win_x64/rfxgen.exe` (`1,477,120` B): `7bc7190ab835f7f2bb36c3ada152c0786cf4b210bee9ae8aca18e07d3c91c4b9`
- `tsgo/package/lib/tsc.exe` (`24,520,544` B): `f9ecfbdc93753d2c972d66a8d0d75f5bd737fd4a5f88b422d9091ea282bcb2c7`
- `scc/scc.exe` (`18,639,360` B): `b22c38e5bd888d98cdc3987cd125b0041fa1154ed4ef59238052d156461324e8`
- `kopia/kopia-0.23.1-windows-x64/kopia.exe` (`53,132,568` B): `96c0946314b50dcc7c5ae9d3ec7e3763e742fcebf7d5cbebdaac3ceee5fb3bd7`
- `direnv/direnv.windows-amd64.exe` (`8,831,488` B): `62a6a16a3473b8e03c2cdc4e2099655bd4284f6da92122b96d78cdce724d4064`
- `crystal/crystal.exe` (`15,607,808` B): `dc5e4cebc5af719165ccd9bcf88a7f1d2f6417ce7b64586fa9abec8f70c39282`
- `crystal/shards.exe` (`1,516,032` B): `9d5ef7d32cae8655d7ec904c834872d496f2f8a521f06b2b303c748c33e8289b`
- `boa/boa-x86_64-pc-windows-msvc.exe` (`35,119,616` B): `aa2ad32bc334827a7d956a52b261e185323863ac7f4093c62af27378a7b79c79`
- `pyrefly/pyrefly.exe` (`35,263,488` B): `1c00750458a66e360d6958ac11833104dabb6e9a170625a2d040065eafe57a98`
- `starship/starship.exe` (`15,308,576` B): `c6a0a7747b5580cd6d1d7e4cb0e71590e2e30f80290e0751b53ac07f9a82f32b`
- `hexyl/hexyl-v0.17.0-x86_64-pc-windows-msvc/hexyl.exe` (`1,069,056` B): `9fa04c965ba6b670580e30f9395c87391fd83bb719d930fa503f92357f40a44a`
- `dust/dust-v1.2.8-x86_64-pc-windows-msvc/dust.exe` (`2,889,728` B): `af5813e77b7e65ba68d13052fd61bb97074e96eae530148b1693783454a5333f`
- `bottom/btm.exe` (`4,909,344` B): `075c5aaadfb5baba8f37f619882fb469ef8d4ea9e7217b2272f1c0949c8e76af`
- `watchexec/watchexec-2.10.0-x86_64-pc-windows-msvc/watchexec.exe` (`10,581,504` B): `53673c0c4c29ed665e4f7c49dc5432854576e92acfc7d6dd82c4ec6a29bf93a7`
- `xh/xh-v0.26.4-x86_64-pc-windows-msvc/xh.exe` (`10,774,016` B): `25d7b97fd094ea0155054f31e4eb3015ef593f3c529c35d36b71b9e7e74e9986`
- `xsv/xsv.exe` (`2,337,280` B): `b72ec6f4389e4e7ba6d2bbf02c54c9e417a4053c256fecef53857a169a1443ab`
- `work/tone.xwb` (`8,972` B, `WBND`): `e8c53a55dc68d30a0891b12bca525bfc171838973a5d69a1d01deaa0b85bf24e`
- `work/sfx_out.wav` (`8,864` B, `RIFF`/`WAVE`): `9d780823d7558ded35576d56ba576cf1c5542c732ce80a9ce962507d0a1f6e53`
- `work/ts_out/hello.js` (`60` B): `dbfd3f1df4e8e307b80e9586582140576fde1618fbac973a15ca4f214e7838e9`

## Verification

- WSL `rustc 1.100.1` (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `52.37s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch33`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 14s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch33`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-865`: `PASS` (`1985` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-865`: `PASS` (`48` progress/trace files validated).
