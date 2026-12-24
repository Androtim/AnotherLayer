# Entry #797: M12 Batch 20 Real Win64 Zig, C++, and Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry797-m12-batch20-zig-renderdoc-assimp-task-win32-apps`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified eight official, unmodified, permissive-licensed Windows x64 open-source releases (kept strictly in `/tmp/al-batch20/` in WSL and never committed) covering established human-written Zig, C++, and Go tools under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`ziglang/zig` `0.17.1`** (MIT, Zig compiler): `zig.exe`
2. **`baldurk/renderdoc` `v1.47`** (MIT, C++ MSVC): `renderdoccmd.exe` + `renderdoc.dll`, plus bundled SPIR-V tools `glslangValidator.exe`, `spirv-as.exe`, `spirv-dis.exe`, `spirv-cross.exe` (Apache-2.0 / BSD-3-Clause)
3. **`wolfpld/tracy` `v0.15.1`** (BSD-3-Clause, C++ MSVC): `tracy-import-chrome.exe`, `tracy-csvexport.exe`, `tracy-update.exe`, `tracy-merge.exe` (plus import audit of `tracy-profiler.exe`)
4. **`microsoft/DirectXMesh` `dec2026`** (MIT, C++ MSVC): `meshconvert.exe`
5. **`floooh/sokol-tools-bin`** (Zlib, C++): `sokol-shdc.exe`
6. **`go-task/task` `v3.55.0`** (MIT, Go): `task.exe`
7. **`gitleaks/gitleaks` `v8.30.1`** (MIT, Go): `gitleaks.exe`
8. **`cli/cli` `v2.108.0`** (MIT, Go): `gh.exe`

Also checked **`assimp/assimp` `v6.0.6`** (BSD-3-Clause, C++ MSVC): the official `windows-x64-v6.0.6.zip` ships the shared library `Release/assimp-vc145-mt.dll` (`5,899,264` B, read-only inspect `279/279` = `100.0%` covered, `0` AMD-only rewrite sites) without a standalone `assimp.exe` CLI binary.

All verified CLI binaries resolved 100% of their Win64 imports on Linux (`unresolved=0`) with zero missing exports, so no duplicate symbol names were added. Two real findings surfaced during live execution and the follow-up audit:

1. **Follow-up outside `win64_os_ext`-only scope (`gitleaks.exe` disk reads):** Running `gitleaks.exe dir gitleaks_scan` failed to read regular disk files with `The handle is invalid.` (`ERROR_INVALID_HANDLE`). Trace inspection showed `gitleaks.exe` called `kernel32.dll!GetConsoleMode` and then routed file reads to `kernel32.dll!ReadConsoleW` instead of `ReadFile`. Root cause: `crates/al-runtime/src/linux64_exec.rs:8210` (`hle_get_console_mode`) returns `1` (`mode = 0x0007`) for every handle that is not a non-TTY stdio sentinel, including regular disk files. Confirming this directly, piped `gitleaks.exe stdin` (where `stdin` is not a TTY so `GetConsoleMode` returns `0`) read all `49` bytes via `ReadFile`, detected the synthetic `github-pat` test token (`Entropy: 4.821928`), and exited with code `1` as expected. Fixing `hle_get_console_mode` to reject non-console handles requires a small follow-up in `crates/al-runtime/`.
2. **Win32/NT path validation and prefix handling fixed in `crates/al-hle/src/win64_os_ext/human_cpp_batch20.rs`:**
   - `cli_batch10_ext::hle_rtl_dos_path_name_to_nt_path_name_u_with_status` (`ntdll.dll!RtlDosPathNameToNtPathName_U_WithStatus`) previously converted `\??\...`, `\\?\UNC\...`, `//?/UNC/...`, `\\.\UNC\...`, plain UNC paths, and `..` traversal segments straight into `\??\...` NT object paths without sandbox validation. It now validates through `human_cpp_batch20::dos_to_nt_local_path` (built on `human_cpp_batch19::unwrap_volume_query_path`) and returns `STATUS_OBJECT_NAME_INVALID` on unsafe paths while accepting `//?/C:/...` and `//./C:/...` local paths.
   - `godot_kernel32_batch6::build_short_path` (`GetShortPathNameW`) stripped only `\\?\`, leaving forward-slash `//?/` extended-length prefixes unsplit. It now uses `human_cpp_batch20::split_extended_prefix`.
   - `godot_batch3::format_final_path_for_win32` stripped only `\\?\` and `\??\`, leaving `//?/` prefixes attached. It now uses `human_cpp_batch20::strip_final_path_prefix`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `ziglang/zig` `0.17.1` (MIT, Zig compiler)
- Imports: `zig.exe` `345/345` across 18 DLLs (`hle=21`, `host=321`, `stub=3`, `unresolved=0`, `190,087,680` B, `190,939` SEH entries, `327,016` relocs).
- `version`: printed `0.17.1` (`exit_code=0`, `hle_calls=815`, `wall=5516.35ms`).
- `env`: printed full Zig environment struct targeting `x86_64-windows` (`exit_code=0`, `hle_calls=837`, `wall=2447.68ms`).
- `zen`: printed the 12-line Zig Zen text (`exit_code=0`, `hle_calls=815`, `wall=2429.05ms`).
- `ast-check hello.zig`: exited `0` on valid source (`hle_calls=820`, `wall=3848.81ms`).
- `ast-check broken.zig`: printed `broken.zig:1:23: error: expected return type expression, found '{'` with caret diagnostic (`exit_code=1`, `hle_calls=823`, `wall=2506.88ms`).
- `fmt --check hello.zig` (unformatted input): printed `hello.zig` and exited `1` (`hle_calls=837`, `wall=4052.97ms`).
- `fmt hello.zig`: formatted `hello.zig` in place (`142` B, `exit_code=0`, `hle_calls=854`, `wall=2572.22ms`), followed by `fmt --check hello.zig` returning `exit_code=0` (`hle_calls=843`, `wall=2420.46ms`).

### 2. `baldurk/renderdoc` `v1.47` + bundled SPIR-V tools (MIT / Apache-2.0 / BSD-3-Clause, C++ MSVC)
- Imports: `renderdoccmd.exe` `185/201` (remaining `16` imports resolved dynamically from side-by-side `renderdoc.dll`, which inspects `410/410` = `100.0%` covered across 24 DLLs with `1` AMD `mwaitx` site).
- `renderdoccmd.exe version`: loaded `renderdoc.dll` and printed `renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd` (`exit_code=0`, `hle_calls=8080`, `wall=3990.72ms`).
- `renderdoccmd.exe help`: listed all 12 subcommands (`capture`, `convert`, `embed`, `extract`, `help`, `inject`, `remoteserver`, `replay`, `test`, `thumb`, `version`, `vulkanlayer`) (`exit_code=0`, `hle_calls=8501`, `wall=569.44ms`).
- `renderdoccmd.exe vulkanlayer --explain`: printed layer registration paths `T:\renderdoc.json` and `T:\x86\renderdoc.json` (`exit_code=0`, `hle_calls=8120`, `wall=526.41ms`).
- `renderdoccmd.exe convert --help`: printed full format conversion options (`exit_code=0`, `hle_calls=9590`, `wall=521.00ms`).
- Bundled shader pipeline (all `unresolved=0`):
  - `glslangValidator.exe` (`238/238`): `-V -o simple.spv simple.frag` produced `simple.spv` (`568` B, `exit_code=0`, `hle_calls=121282`, `wall=2311.40ms`).
  - `spirv-dis.exe` (`174/174`): `-o simple.spvasm simple.spv` produced `simple.spvasm` (`1,586` B, `exit_code=0`, `hle_calls=4023`, `wall=133.04ms`).
  - `spirv-as.exe` (`178/178`): `-o simple_rt.spv simple.spvasm` reassembled `simple_rt.spv` (`568` B, `exit_code=0`, `hle_calls=662`, `wall=111.74ms`).
  - `spirv-cross.exe` (`86/86`): emitted `simple.hlsl` (`445` B, HLSL SM5.0, `wall=2440.38ms`), `simple.metal` (`338` B, MSL, `wall=166.91ms`), and `simple.out.frag` (`153` B, GLSL 450, `wall=211.65ms`), all `exit_code=0`.

### 3. `wolfpld/tracy` `v0.15.1` (BSD-3-Clause, C++ MSVC)
- Imports: `tracy-import-chrome.exe` `152/152`, `tracy-csvexport.exe` `144/144`, `tracy-update.exe` `228/228`, `tracy-merge.exe` `151/151` (all `unresolved=0`); `tracy-profiler.exe` audited `504/504` on Linux HLE (17 `WLDAP32.dll` imports handled by `cli_batch9_ext`).
- `tracy-import-chrome.exe trace.json trace.tracy`: converted Chrome trace JSON into `trace.tracy` (`313` B, `exit_code=0`, `hle_calls=1185`, `wall=1825.61ms`).
- `tracy-csvexport.exe trace.tracy`: exported `draw_mesh,,0,1300000,43.333333,1,1300000,1300000,1300000,0.000000` and `frame,,0,3000000,100.000000,1,3000000,3000000,3000000,0.000000` (`exit_code=0`, `hle_calls=575`, `wall=1003.41ms`).
- `tracy-csvexport.exe -u trace.tracy`: exported unwrapped zone events (`draw_mesh,,0,200000,1300000,1,` and `frame,,0,0,3000000,1,`, `exit_code=0`, `hle_calls=431`, `wall=163.52ms`).
- `tracy-update.exe trace.tracy trace_upd.tracy`: recompressed `313` B -> `263` B (`84.03% change`, `exit_code=0`, `hle_calls=249`, `wall=167.14ms`).
- `tracy-merge.exe -o merged.tracy trace.tracy trace_upd.tracy`: merged both traces (`Total zones: 8`, `Total threads: 2`, `merged.tracy` `349` B, `exit_code=0`, `hle_calls=800`, `wall=1180.12ms`).

### 4. `microsoft/DirectXMesh` `dec2026` (MIT, C++ MSVC)
- Imports: `meshconvert.exe` `186/186` across 13 DLLs (`hle=10`, `host=175`, `stub=1`, `unresolved=0`).
- `-y -sdkmesh -o quad.sdkmesh tri.obj`: converted 4 vertices / 2 faces to `quad.sdkmesh` (`10,432` B, `exit_code=0`, `hle_calls=327`, `wall=232.55ms`).
- `-y -cmo -o quad.cmo tri.obj`: converted to `quad.cmo` (`557` B, `exit_code=0`, `hle_calls=334`, `wall=153.09ms`).
- `-y -vbo -o quad.vbo tri.obj`: converted to `quad.vbo` (`148` B, `exit_code=0`, `hle_calls=290`, `wall=124.28ms`).

### 5. `floooh/sokol-tools-bin` (Zlib, C++)
- Imports: `sokol-shdc.exe` `91/91` (`hle=15`, `host=75`, `stub=1`, `unresolved=0`).
- `--version`: printed `sokol-shdc: unknown flag --version` with expected `exit_code=10` (`hle_calls=1064`, `wall=350.23ms`).
- `-i quad.glsl -o quad.glsl.h -l glsl430:hlsl5`: generated `quad.glsl.h` (`12,277` B C header, `exit_code=0`, `hle_calls=62156`, `wall=1375.29ms`).
- `-i quad.glsl -o quad_multi.h -l glsl430:hlsl5:metal_macos:wgsl -r`: cross-compiled to 4 shading languages with reflection metadata in `quad_multi.h` (`26,128` B, `exit_code=0`, `hle_calls=124793`, `wall=706.72ms`).

### 6. `go-task/task` `v3.55.0` (MIT, Go)
- Imports: `task.exe` `48/48` (`hle=10`, `host=38`, `unresolved=0`).
- `--version`: printed `3.55.0` (`exit_code=0`, `hle_calls=1724`, `wall=3234.75ms`).
- `--list-all` and `--list-all --json`: parsed `Taskfile.yml` and emitted task list and JSON (`D:\Taskfile.yml`, `exit_code=0`, `hle_calls=1645` / `2132`).
- `--summary hello`: printed task summary and command (`exit_code=0`, `hle_calls=1701`, `wall=706.29ms`).
- `--dry build`: resolved `deps: [prep]` and template variable `{{.PROJECT}}` (`exit_code=0`, `hle_calls=1568`, `wall=643.80ms`).
- `hello`: executed `echo "hello from task"` and printed `hello from task` (`exit_code=0`, `hle_calls=1667`, `wall=686.95ms`).
- `build`: executed dependency `prep` (`prep AnotherLayer`) followed by `build` (`build ok`) (`exit_code=0`, `hle_calls=1695`, `wall=571.72ms`).

### 7. `gitleaks/gitleaks` `v8.30.1` (MIT, Go)
- Imports: `gitleaks.exe` `48/48` (`hle=9`, `host=39`, `unresolved=0`).
- `version`: printed `8.30.1` (`exit_code=0`, `hle_calls=1926`, `wall=1402.00ms`).
- `stdin --no-banner --no-color -v` (synthetic test token, redacted here): scanned `49` bytes, matched `RuleID: github-pat` (`Entropy: 4.821928`), printed `WRN leaks found: 1`, and returned expected `exit_code=1` (`hle_calls=2330`, `wall=650.96ms`).
- `dir --no-banner --no-color -v gitleaks_scan`: exposed the `hle_get_console_mode` regular-file bug in `crates/al-runtime/src/linux64_exec.rs:8210` (documented above as a follow-up outside `win64_os_ext`).

### 8. `cli/cli` `v2.108.0` (MIT, Go)
- Imports: `gh.exe` `48/48` (`hle=10`, `host=38`, `unresolved=0`).
- `--version`: printed `gh version 2.108.0 (2026-12-16)` (`exit_code=0`, `hle_calls=1987`, `wall=654.94ms`).
- `completion -s bash`: emitted full bash completion script (`exit_code=0`, `hle_calls=2084`, `wall=501.57ms`).
- `alias list`: printed `co: pr checkout` (`exit_code=0`, `hle_calls=2451`, `wall=591.86ms`).
- `config list`: printed all 16 default config keys (`exit_code=0`, `hle_calls=2258`, `wall=529.34ms`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch20.rs` (new):**
   - Added `dos_to_nt_local_path(&str, Option<&str>) -> Option<String>`, `split_extended_prefix(&str) -> (&str, &str)`, and `strip_final_path_prefix(&str) -> &str` built on `human_cpp_batch19::unwrap_volume_query_path`.
   - Wired empty `classify_export` / `lookup_export` (zero duplicate export names).
   - Added 5 unit tests covering no-duplicate exports, valid local/extended/device/relative paths, UNC/NT/empty/traversal rejections, forward/backslash extended prefix splitting and stripping, `build_short_path` on `//?/`, and integrated sandbox checks on `hle_rtl_dos_path_name_to_nt_path_name_u_with_status`.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:** Registered `pub mod human_cpp_batch20;` and wired `classify_export` / `lookup_export` (+3 lines).
3. **`crates/al-hle/src/win64_os_ext/cli_batch10_ext.rs`:** Delegated `dos_to_nt_path` to `human_cpp_batch20::dos_to_nt_local_path` and returned `STATUS_OBJECT_NAME_INVALID` for unsafe paths.
4. **`crates/al-hle/src/win64_os_ext/godot_kernel32_batch6.rs`:** Delegated `build_short_path` extended-length prefix split to `human_cpp_batch20::split_extended_prefix`.
5. **`crates/al-hle/src/win64_os_ext/godot_batch3.rs`:** Delegated `format_final_path_for_win32` prefix stripping to `human_cpp_batch20::strip_final_path_prefix`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly in `/tmp/al-batch20/` in WSL (never committed).

| Archive / File | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `zig-x86_64-windows-0.17.1.zip` | 100,343,666 | `b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e` | `https://ziglang.org/download/0.17.1/zig-x86_64-windows-0.17.1.zip` (MIT) |
| `RenderDoc_1.47_64.zip` | 101,729,763 | `b51712e58d40066b34ca30c7869d15f72e4b5c001b2d92232f6783a636d5a3c1` | `https://renderdoc.org/stable/1.47/RenderDoc_1.47_64.zip` (MIT) |
| `windows-x64-v6.0.6.zip` (`assimp`) | 18,664,122 | `e610390f681f1afd3a8de88dd32162aa8e9be5a468176517db73ab0c42f75bcc` | `https://github.com/assimp/assimp/releases/download/v6.0.6/windows-x64-v6.0.6.zip` (BSD-3-Clause) |
| `windows-0.15.1.zip` (`tracy`) | 30,786,096 | `1fd17683dc6b3abe9fab5c61fb9a65d1b752ba642eab4c47fa4096bac9ef6443` | `https://github.com/wolfpld/tracy/releases/download/v0.15.1/windows-0.15.1.zip` (BSD-3-Clause) |
| `meshconvert.exe` (`DirectXMesh`) | 267,584 | `a384907b34459e35f5a0c7a208e256b2ba789fbc73d7f0887eea2a248aaa3660` | `https://github.com/microsoft/DirectXMesh/releases/download/dec2026/meshconvert.exe` (MIT) |
| `sokol-shdc.exe` | 7,883,776 | `10bd643a869cbacff606c28aa44f79a55ad545981c907889b6fb28bc8977b380` | `https://raw.githubusercontent.com/floooh/sokol-tools-bin/master/bin/win32/sokol-shdc.exe` (Zlib) |
| `task_windows_amd64.zip` (`v3.55.0`) | 18,861,146 | `f2f584bb9707daddd351c60e95f18ccee0d9215e95153364a09d78a08a9e5a4c` | `https://github.com/go-task/task/releases/download/v3.55.0/task_windows_amd64.zip` (MIT) |
| `gitleaks_8.30.1_windows_x64.zip` | 8,438,883 | `d29144deff3a68aa93ced33dddf84b7fdc26070add4aa0f4513094c8332afc4e` | `https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_windows_x64.zip` (MIT) |
| `gh_2.108.0_windows_amd64.zip` | 15,420,133 | `fbf16c540c4c167fd0b55da15e52cd62ee47a36bdb54e3092583699eff301ef7` | `https://github.com/cli/cli/releases/download/v2.108.0/gh_2.108.0_windows_amd64.zip` (MIT) |

### Key Extracted Binaries and Verified Outputs

- `zig.exe` (`190,087,680` B): `8d6f248cdb0fc2ecd5e17c5282ef3f8a4b614beac12e6d27d12462cde59fe56b`
- `renderdoccmd.exe` (`577,312` B): `25ea19261594486fc5ece4322b4e923df36842f059854a4279a01db2bc1734ad`
- `renderdoc.dll` (`27,706,656` B): `a81e3f5fda89039886f34ed6d34b6718a399cb230204d43011d90687c4da4726`
- `glslangValidator.exe` (`5,143,552` B): `c56a94c99f5bceea0224e09ea49d46dfd73ae9402efa98079bb386e15e793184`
- `spirv-as.exe` (`437,248` B): `e661ecdfebecb7a6a9f0f1a7f394969725d48f847a94a9baf5e04f4168195eee`
- `spirv-dis.exe` (`441,344` B): `af991e8c51836b0d418b61ce88c86bbdb0acbe687d96de9601d3a271f06d34a4`
- `spirv-cross.exe` (`2,297,344` B): `50065b29dcd25ca0315ef9ae7b081f2e7f7570d51393bba686e59a30bd6d77d2`
- `assimp-vc145-mt.dll` (`5,899,264` B): `3b51235ec11b989a7125d3e6268be9e704f68aea7d48ca2fd622bf3e09d2bbb6`
- `tracy-import-chrome.exe` (`13,950,464` B): `3ddf09278cf9365a86bd7a7d9b306415fa3b1564b24cbbdb00b116cde993831a`
- `tracy-csvexport.exe` (`13,888,512` B): `1c24b96bfab585c9aedb7311075a6922e3cb06f7604f5a379cfa8537eadbb6b8`
- `tracy-update.exe` (`14,035,968` B): `33ab91c62fdacc40fc6cc2dedf3bda8ed012ae905da1d67878a5ff9188feb4b9`
- `tracy-merge.exe` (`14,113,280` B): `6dcce73b7f708263ddc212f52d0e1cb8da679fc571d11fe936937240a64006c5`
- `task.exe` (`58,590,720` B): `4762433e51f1b9513f85fe978b71c328d3613e60b34e1d9213eff983f95f3043`
- `gitleaks.exe` (`22,575,104` B): `17157e2ee8b76fc8b1d8bee607a250e34b8a8023c8bc81822d4b5ee4d78fcb7c`
- `gh.exe` (`42,445,624` B): `0f91a3524706cd8dd4842ba269d972952683e5380dbf73c86330195e7a6e8cab`
- `work/hello.zig` (`142` B): `ccdf90847f2f77a789a1405ae77ee2ec60a4793059b9fabef3b92ce42b721a60`
- `work/quad.sdkmesh` (`10,432` B): `8ffc03c8184839239eb70e3909527e8b74e2f9e469ed2ff949f1c91cefd835fe`
- `work/quad.cmo` (`557` B): `56e83957d4bcbfe84b5c2a02c381ac5a505b902102f0d8862c62c19c0d72a3fb`
- `work/quad.vbo` (`148` B): `cb25d86a8f4fb0fc048081709d4213856272160a7520a54308444efaf3490db9`
- `work/quad.glsl.h` (`12,277` B): `2483bab36a88ac1dec49d3d4c34ef17821b2cb2c6a49d5fa34cfafad9bb9fe1c`
- `work/quad_multi.h` (`26,128` B): `96b6bce9f14bf3e4ead1786827dfaf8727e1b9e543b5ea25b765924424d9baab`
- `work/trace.tracy` (`313` B): `0c4f456e7f8344d7f5b65e23bd185f066e318939863d69b8190aedd2e1827553`
- `work/trace_upd.tracy` (`263` B): `8209067c22eb1fdf9aa5d99b4424055a36aaf5c72a260ead0f477bbd3eace295`
- `work/merged.tracy` (`349` B): `45063ddd6cdc7e675f47ac387244e4ea31bc6cbd729e440559bba93fa49c4c7d`
- `work/simple.spv` (`568` B): `4d9e008eb4cc5e9edde3d36b13b0882e32fa29f921dd0b3e3c24770c3a0e397b`
- `work/simple.spvasm` (`1,586` B): `461424f766be195c89e44b6a5e1e99a5560552b79b78cf767777829d217044f1`
- `work/simple_rt.spv` (`568` B): `c6bbeef3940a66f3ce9756c2438074fe18aaf81ba5b9bcb22f746bc36b4df602`
- `work/simple.hlsl` (`445` B): `e49479ce229b7ca28b25411bc5a0c623942273e185ebd4883199a558f1e2aef2`
- `work/simple.metal` (`338` B): `38a1f5bbf8c18c775f954abd0358bcf533a27e4304ad7ee969004e4f4bc002ef`
- `work/simple.out.frag` (`153` B): `aefd33cdcf573398a4033e09bb3e910dd00968fb285cdba98beba220fb9006eb`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch20 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib cli_batch10_ext::tests -- --test-threads=1`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib godot_kernel32_batch6::tests -- --test-threads=1`: passed (`6 passed; 0 failed; 0 ignored; 0.02s`).
  - `cargo test -p al-hle -j 2 --lib godot_batch3::tests -- --test-threads=1`: passed (`10 passed; 0 failed; 0 ignored; 0.02s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch20 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.09s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.04s`).
- Policy checks (`D:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root D:\AnotherLayer-wt-797`: passed (`1634` files scanned).
  - `xtask devlog-check --root D:\AnotherLayer-wt-797`: passed (`48` progress/trace files validated).
