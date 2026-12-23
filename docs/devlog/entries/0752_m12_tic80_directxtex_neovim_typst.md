# Entry #752: M12 Battle-Tested Windows Apps (`TIC-80`, `DirectXTex texconv`, `Neovim`, `Typst`)

**Date:** 2026-12-23
**Branch:** `entry752-m12-tic80-directxtex-neovim-typst`
**Milestone:** M12 (App Compatibility)

## Summary

Tested four official, unmodified Windows x64 open-source releases (strictly permissive licenses, downloaded into `/tmp/al_test_752/` outside the repo) under `al-run` on Linux (WSL/WSLg). Added `37` missing Win64 exports in `crates/al-hle/src/win64_os_ext/human_cpp_batch10.rs` and fixed a real stack-cookie overwrite bug in `human_cpp_batch2.rs` (`std::_Locinfo` ctor clearing `0x80` bytes instead of `0x68` bytes).

- **`TIC-80 v1.4.1` (MIT, C / SDL2 / D3D11 fantasy computer GUI, `tic80.exe`):**
  - Static inspection passed out of the box: `235/235` symbols covered (`native_forward=67`, `hle_implemented=161`, `hle_stubbed=7`, `unsupported=0`).
  - Live WSLg Wayland run captured `1024x576` PNGs at frame 30 (iconic red/yellow vertical boot flash) and frame 120 (`tic80_120.png`, `non_black_px=589824`, `sha256=617d8e24b248cbc9a889766ad39d2443984c1bdc455fe7a035ac407fd87c87f3`).
  - Visual inspection via `read_file` confirmed the crisp rainbow boot console (`TIC-80 tiny computer`, `version 1.4.1 (b3dbd59)`, `https://tic80.com (C) 2017-2026`, `hello! type help for help`, `>_` prompt cursor).
  - Exited cleanly via `ExitProcess` (`exit_code=0`, `hle_calls=47,324`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, `121` frames presented, `wall=3909.58ms` on `llvmpipe`).
- **`Microsoft DirectXTex texconv.exe` `dec2026` / `2026.12.15.2` (MIT, C++ DirectX / WIC / OpenMP texture tool):**
  - Initial run failed with `26` unresolved imports (`25` wide-char `MSVCP140.dll` `basic_ios<wchar_t>`, `basic_streambuf<wchar_t>`, `basic_istream<wchar_t>`, `ios_base::operator!`, `locale::global`, and `codecvt<wchar_t, char, _Mbstatet>` exports plus `VCOMP140.DLL!_vcomp_flush`).
  - After adding those exports, `texconv.exe` reached `183/183` static coverage (`unsupported=0`), then hit `__security_check_cookie` (`int 0x29` at `texconv.exe+0x5310d`) inside `std::locale::locale(const char*)`. Disassembly showed `std::_Locinfo` sits at `[rsp+0x60]` with the caller security cookie at `[rsp+0xd0]`, while `human_cpp_batch2::hle_locinfo_ctor_cat` and `hle_locinfo_ctor_name` zeroed `0x80` bytes (clobbering `[rsp+0xd0]`). Changing the zeroed size to `0x68` bytes resolved the crash completely.
  - Live DDS conversions from a real `256x256` RGBA TGA (`input_256.tga`) all succeeded with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, and `live_com_leaked=0`:
    - `input_256_rgba.dds` (`R8G8B8A8_UNORM`, `-m 1`): `262,272` B (`magic=DDS `, `header_sz=124`, `256x256`, `mips=1`, `wall=460.42ms`).
    - `input_256_bc1.dds` (`BC1_UNORM`, `-m 1 -singleproc`): `32,896` B (`magic=DDS `, `header_sz=124`, `256x256`, `mips=1`, `fourcc=DXT1`, `wall=2097.79ms`).
    - `input_256_bc7.dds` (`BC7_UNORM`, `-m 1 -nogpu -singleproc`): `65,684` B (`magic=DDS `, `header_sz=124`, `256x256`, `mips=1`, `fourcc=DX10`, `dxgi=98`, `wall=12212.28ms`).
  - Follow-up notes (outside strict scope of this entry):
    - Reading PNG input and generating mipmaps via WIC hit `0x80004001` (`E_NOTIMPL`) in `wic_com`.
    - Default multi-threaded BC1 compression entered `VCOMP140.DLL!_vcomp_fork` and faulted at `texconv.exe+0x3afc3` (read at `0x12`); `-singleproc` works cleanly.
    - DirectCompute BC7 compression on `llvmpipe` returned `0x80070057` (`E_INVALIDARG`); `-nogpu -singleproc` runs the CPU BC7 codec cleanly.
- **`Neovim v0.13.0` (Apache-2.0, C + LuaJIT editor, `nvim.exe` + `lua51.dll`):**
  - Initial run reported `87` unresolved imports: `strtoimax`, `GetConsoleTitleA`, `getprotobyname`, `getprotobynumber`, and `VCRUNTIME140.dll!__DestructExceptionObject` (blocking `lua51.dll`), followed by `6` missing `api-ms-win-crt-stdio-l1-1-0.dll` exports (`__stdio_common_vsprintf_p`, `__stdio_common_vfprintf_p`, `__stdio_common_vfprintf_s`, `__stdio_common_vswprintf_p`, `__stdio_common_vfwprintf_p`, `__stdio_common_vfwscanf`).
  - After adding all `11` exports in `human_cpp_batch10.rs`, `lua51.dll` reached `138/138` static coverage (`unsupported=0`).
  - `nvim.exe --version` printed `NVIM v0.13.0` / `Build type: Release` / `LuaJIT 2.1.1795877850` and exited cleanly (`exit_code=0`, `hle_calls=2,237`, `hle_errors=0`, `wx_violations=0`, `live_com_leaked=0`, `wall=583.43ms`).
  - `nvim.exe --headless -u NONE -i NONE -l nvim_test.lua` created a buffer via Lua, executed real Vim normal-mode edits (`ggdd`, `oinserted line via normal mode`), evaluated LuaJIT `2 + 2 = 4`, printed `NVIM_TEST_OK lines=3`, and wrote the exact edited 3-line output file to disk.
  - Follow-up note: after completing the Lua script and writing the output file, `nvim.exe` stalled during final process teardown (both with `vim.cmd("qa!")` and `os.exit(0)`), requiring `timeout`.
- **`Typst v0.15.1` (Apache-2.0, Rust typesetting engine, `typst.exe`):**
  - Static inspection passed out of the box: `233/233` symbols covered (`native_forward=100`, `hle_implemented=129`, `hle_stubbed=4`, `unsupported=0`).
  - `typst.exe --version` printed `typst 0.15.1 (9dfd3a08)` (`exit_code=0`, `hle_calls=2,107`, `hle_errors=0`, `wx_violations=0`, `wall=1380.46ms`).
  - `typst.exe compile sample.typ sample.pdf` produced a valid `14,347`-byte `%PDF-1.7` file (`exit_code=0`, `hle_calls=21,021`, `wall=1075.48ms`).
  - `typst.exe compile entry752.typ entry752.pdf` (A4 page, heading, formatted table, display integral math) produced a valid `27,931`-byte `%PDF-1.7` file ending with `xref 26438 %%EOF` (`exit_code=0`, `hle_calls=46,988`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, `wall=1086.44ms`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch10.rs` (new):**
   - `msvcp140.dll` (`25` exports): `ios_base::operator!`, `basic_ios<wchar_t>` ctor/dtor/`setstate`/`widen`/`imbue`, `basic_streambuf<wchar_t>` ctor/dtor/`_Init`/`getloc`/`sbumpc`/`sgetc`/`snextc`/`showmanyc`/`xsgetn`/`xsputn`, `basic_istream<wchar_t>` ctor/dtor/`_Ipfx`, `locale::global`, and `codecvt<wchar_t, char, _Mbstatet>` (`id`, `_Getcat`, `in`, `out`, `unshift`) with real UTF-8 <-> UTF-16 conversion including surrogate pairs and static singleton vtable handlers (`_Incref`/`_Decref`).
   - `vcomp140.dll` (`1` export): `_vcomp_flush` (`SeqCst` atomic fence).
   - `ucrtbase.dll` (`7` exports): `strtoimax` (reusing `godot_batch4::hle_crt_strtoll`), plus `__stdio_common_vsprintf_p`, `__stdio_common_vfprintf_p`, `__stdio_common_vfprintf_s`, `__stdio_common_vswprintf_p`, `__stdio_common_vfwprintf_p`, and `__stdio_common_vfwscanf` (delegating to existing `ucrt_cli_ext`, `cli_batch8_ext`, `cli_batch18_ext`, and `gui_apps_batch8` handlers).
   - `kernel32.dll` / `kernelbase.dll` (`1` export): `GetConsoleTitleA`.
   - `vcruntime140.dll` / `vcruntime140_1.dll` (`1` export): `__DestructExceptionObject`.
   - `ws2_32.dll` / `wsock32.dll` (`2` exports): `getprotobyname` (`#53`) and `getprotobynumber` (`#54`) backed by static IANA protocol descriptors (`ip`, `icmp`, `igmp`, `tcp`, `udp`, `ipv6`, `icmpv6`).
   - Added 4 unit tests covering resolution/classification of all 37 exports, wide streambuf + UTF-8/UTF-16 `codecvt` roundtrips (including astral code point), wide `basic_ios`/`basic_istream` state transitions, CRT/console/`_vcomp_flush`/`protoent` contracts, and a regression test for the `0x68`-byte `std::_Locinfo` limit.
2. **`crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs`:**
   - Reduced `hle_locinfo_ctor_cat` and `hle_locinfo_ctor_name` zero-fill length from `0x80` to `0x68` bytes to match MSVC x64 `sizeof(std::_Locinfo)` and prevent overwriting caller stack cookies.
3. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `human_cpp_batch10` in module list, `classify_win64_os_symbol`, and the matching DLL arms (`ucrtbase.dll`/`msvcrt.dll`, `ws2_32.dll`, `kernel32.dll`/`kernelbase.dll`, `vcruntime140.dll`/`vcruntime140_1.dll`, `msvcp140.dll`, and `vcomp140.dll`).

## Official Archives and Binaries

All files were downloaded into `/tmp/al_test_752/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `tic80-v1.4-win.zip` | `4,363,607` B | `7324229f8f3526f95ca00dd18452b5e3242c68472e507ce6ab182c185f13ac13` | `nesbox/TIC-80` `v1.4.1` (MIT) |
| `texconv.exe` | `969,536` B | `0b45ededa2cd2ef99e90bdbbc4c201ed96e1cf6497ce188c8a6aedca91f7fa3c` | `microsoft/DirectXTex` `dec2026` (MIT) |
| `nvim-win64.zip` | `13,140,088` B | `9d740f043722c2c400d36d8ca3fd2e56b8b4438c2dc52e4070111a91194537b8` | `neovim/neovim` `v0.13.0` (Apache-2.0) |
| `typst-x86_64-pc-windows-msvc.zip` | `22,463,684` B | `19ce3551153c2fe7ee9fa2f95208310c8f4d3209fedb699e0333faf8913f6736` | `typst/typst` `v0.15.1` (Apache-2.0) |

### Key Extracted Binaries

| Binary | Size | SHA-256 | Static Imports |
| :--- | :---: | :--- | :---: |
| `tic80.exe` | `10,469,376` B | `19e19da139c3a3e49a4ddbdfc634a1969a0240b3554ff3ef4fe15873408b6e7c` | `235/235` (`unsupported=0`) |
| `texconv.exe` | `969,536` B | `0b45ededa2cd2ef99e90bdbbc4c201ed96e1cf6497ce188c8a6aedca91f7fa3c` | `183/183` (`unsupported=0`) |
| `nvim.exe` | `7,354,880` B | `08ccb1138742cc9cfd973929b12a814bbcd719b9a31fe41c7013c03086cdcc0e` | `421/504` (own imports 100%, `lua51.dll` `138/138`) |
| `lua51.dll` | `557,568` B | `43eeda35cdac1c00589e99b42702e5ad5ce65dc797d525d18f30f538316abc8a` | `138/138` (`unsupported=0`) |
| `typst.exe` | `52,487,680` B | `081217a463adb006f8894b44227fe4b9c9e91fc85f5463d5948e8370db9bb31e` | `233/233` (`unsupported=0`) |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 04s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 16s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`586 passed; 0 failed; 0 ignored; 10.59s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.05s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
- `xtask policy --root D:\AnotherLayer-wt-752`: `PASS` (`1432` files scanned).
- `xtask devlog-check --root D:\AnotherLayer-wt-752`: `PASS` (`48` progress/trace files validated).
