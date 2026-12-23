# Entry #748: M12 Battle-Tested BSD/MIT/PD Windows Apps (`Notepad3`, `Far Manager`, `Go 1.27`, `7za`, `PuTTY`, `lazygit`)

**Date:** 2026-12-23
**Branch:** `entry748-m12-notepad3-far-fossil-go`
**Milestone:** M12 (App Compatibility)

## Summary

Tested official, unmodified Windows x64 open-source releases (strictly permissive licenses, downloaded into `/tmp/al_test_748/` outside the repo) under `al-run` on Linux (WSL/WSLg), closing all 40 missing Win64 imports that blocked `Far Manager 3.0` (`Far.exe`):

- **`Far Manager 3.0.6770.5088` x64 (BSD-3, C++ Win32 console file manager):**
  - Before this entry, `Far.exe` failed to launch with `40` unresolved PE64 imports across `9` DLLs (`ADVAPI32.dll`, `KERNEL32.dll`, `MPR.dll`, `NETAPI32.dll`, `ole32.dll`, `RPCRT4.dll`, `SETUPAPI.dll`, `USER32.dll`, and `WINSPOOL.DRV`). Static inspection reported `442` symbols (`hle_implemented=287`, `unsupported=51`, `covered=88.5%`).
  - Added `crates/al-hle/src/win64_os_ext/human_cpp_batch9.rs` (wired into `mod.rs`) implementing all `40` missing exports cleanly (reusing existing `cfgmgr32.dll` `CM_*` handlers for `setupapi.dll`, forwarding `winspool.drv.dll!#203` to `GetDefaultPrinterW`, and allocating `NetServerGetInfo` through `userenv_net_ext`'s tracked `NetApiBufferAllocate`).
  - After rebuilding `al-run`, `Far.exe /?` and `Far.exe /h` both ran cleanly and printed `Far Manager, version 3.0.6770.0 x64` usage help (`exit_code=0 (ExitProcess)`, `hle_calls=2154-2155`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`).
  - Note: static `--inspect` on `Far.exe` moved to `hle_implemented=326`, `native_forward=67`, `hle_stubbed=6`, `unsupported=43` (`covered=90.3%`); `al-run --exec` resolved all runtime imports with `0` errors. (`luafar3.dll` plugin imports remain separate at `61.5%` covered, while `lua51.dll` and `sqlite3.dll` are both `100.0%` covered.)
- **`Notepad3 7.26.602.1` x64 Portable (BSD-3, C/C++ native Win32 editor + `np3encrypt.exe` + `minipath.exe`):**
  - Static inspection reached `548/548` (`Notepad3.exe`), `385/385` (`minipath.exe`), and `74/74` (`np3encrypt.exe`), all `unsupported=0`.
  - Captured `Notepad3.exe --capture notepad3_init.png --max-frames 1` under WSLg (`986x1140`, `non_black_px=1123961`, `sha256=0ad843bfa1cfa66164ebe0d831004ca043651aaf0afe9ef5136add81dcb9199d`) and inspected the PNG via `read_file`: title bar (`Notepad3`) with min/max/close buttons, all 7 native Win32 menus (`File`, `Edit`, `Search`, `View`, `Appearance`, `Settings`, `Help`), toolbar row, line-number gutter with caret, and full status bar (`Ln 1 / 1`, `Col 1 / 0`, `Eval --`, `Sel --`, `SLn --`, `Occ -/-`, `0 bytes`, `Unicode (UTF-8)`, `CR+LF`, `INS`, `STD`, `Common Base`). Exited cleanly (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`).
  - Follow-up notes: toolbar icons rendered as simple placeholder shapes, and passing `sample.cpp` / `D:\sample.cpp` via `--guest-args` produced the same initial empty document frame.
  - **`np3encrypt.exe`:** completed a full file encrypt (`ef`) and decrypt (`df`) roundtrip with byte-for-byte match (`roundtrip match: True`, `exit_code=0`, `hle_errors=0`, `wx_violations=0`).
- **`Go 1.27.5` Official Windows x64 toolchain (BSD-3, `go.exe`, `gofmt.exe`, `compile.exe`, `link.exe`):**
  - Static inspection reached `48/48` (`go.exe`) and `49/49` (`gofmt.exe`), both `unsupported=0`.
  - Passed `go version` (`go version go1.27.5 windows/amd64`), `go env`, `go list fmt`, `go list -f {{.Deps}} crypto/sha256` (full transitive stdlib dependency graph resolved from `T:\`), `gofmt main.go`, `compile.exe -V` (`compile version go1.27.5`, `126,754` relocs, `17,115` SEH entries), and `link.exe -V` (`link version go1.27.5`, `34,924` relocs, `5,175` SEH entries), all with `exit_code=0`, `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.
  - Follow-up note: `go build` and `go doc` timed out past 15s-60s (likely subprocess invocation or pipe handling when `go.exe` spawns child tools).
- **`7-Zip` `7za.exe` 26.06 x64 (Public Domain / BSD, from official `7z2606-extra.7z`):**
  - Note: the standalone `7zr.exe` release asset (`600,064` B) is 32-bit x86 (PE32), so the official 64-bit `x64/7za.exe` from `7z2606-extra.7z` was tested instead.
  - Static inspection reached `145/145` (`7za.exe`), `73/73` (`7za.dll`), and `45/45` (`7zxa.dll`), all `unsupported=0`.
  - Passed full compression, listing, integrity test, extraction (byte-for-byte match on both `hello.txt` and `data.json`), zip creation, and SHA-256 hashing (`87439536812e8e60e7b7607ff5eb791f870e848d401d3de182501c484e75e538`), all with `exit_code=0`, `hle_errors=0`, `wx_violations=0`.
- **Additional permissive classic C / Go binaries tested (`PuTTY` 0.85 MIT, `lazygit` 0.68.0 MIT):**
  - `fossil-scm.org` download URLs were gated behind a JavaScript browser proof-of-work verification page, so Fossil was skipped rather than bypassing that check, and `PuTTY`/`plink`/`lazygit` were tested in addition.
  - `plink.exe -V` printed `plink: Release 0.85` (`exit_code=0`, `hle_errors=0`, `wx_violations=0`).
  - `lazygit.exe --version` and `--help` both passed (`exit_code=0`, `hle_errors=0`, `wx_violations=0`, `101,756` relocs).
  - `putty.exe` passed static inspection (`348/348`, `unsupported=0`) and drew its terminal window cursor (`641x385`, `non_black_px=128`), but showed `PuTTY Fatal Error: Network error: Socket is not connected` via `MessageBoxA` (noted as a follow-up socket/dialog behavior).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch9.rs` (new, 46 KiB):**
   - `advapi32.dll`: `DecryptFileW`, `EncryptFileW`, `PrivilegeCheck`.
   - `kernel32.dll` / `kernelbase.dll`: `AddConsoleAliasW`, `GetConsoleAliasW`, `GetConsoleAliasesLengthW`, `GetConsoleAliasesW`, `GetConsoleAliasExesLengthW`, `GetConsoleAliasExesW`, `GetConsoleDisplayMode`, `GetConsoleFontSize`, `EnumSystemCodePagesW`, `GetCalendarInfoW`, `GetNumberFormatW`.
   - `mpr.dll`: `WNetOpenEnumW`, `WNetEnumResourceW`, `WNetCloseEnum`, `WNetGetUniversalNameW`.
   - `netapi32.dll`: `NetServerGetInfo` (levels `100` and `101`, allocated via `userenv_net_ext`'s tracked `NetApiBufferAllocate`).
   - `ole32.dll`: `CreateFileMoniker`.
   - `rpcrt4.dll`: `UuidHash`.
   - `setupapi.dll`: `CM_Get_Child`, `CM_Get_Sibling`, `CM_Get_Device_Interface_List_SizeW`, `CM_Get_Device_Interface_ListW`, `CM_Locate_DevNodeW`, `CM_Get_DevNode_Status`, `CM_Request_Device_EjectW` (delegating to existing `cfgmgr32.dll` implementations in `gui_apps_batch4/6/7/8`).
   - `user32.dll`: `CharLowerBuffA`, `CharUpperBuffA`, `CharToOemBuffA`, `GetLastActivePopup`, `IsCharAlphaA`, `IsCharAlphaW`, `IsCharLowerA`, `IsCharUpperA`.
   - `winspool.drv.dll`: `#203` (forwarding to `GetDefaultPrinterW` in `gui_apps_batch2`), `StartDocPrinterW`, `WritePrinter`, `EndDocPrinter`.
   - Added 4 unit tests covering resolution/classification of all 40 symbols, console alias roundtrips, calendar/number formatting/UUID hash/char/WNet contracts, and `NetServerGetInfo` alloc/free leak freedom.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `human_cpp_batch9` in module list, `classify_win64_os_symbol`, and the matching DLL arms of `lookup_win64_os_export` (without touching `comctl32.dll`).

## Official Archives and Binaries

All files were downloaded into `/tmp/al_test_748/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `Notepad3_7.26.602.1_x64_Portable.zip` | `6,868,273` B | `4f8d02c5c1d5943cd0495c4322ee2e3d07c4734f15d29e2e24ae6f5fcbc1a9eb` | `rizonesoft/Notepad3` `7.26.602.1` (BSD-3) |
| `Far_3.0.6770.5088_x64_20261222_62d8a4d.7z` | `12,133,956` B | `97300522f34462a9521521008ddd4f9055c3304f75eded0125227e9dd564d0d0` | `FarGroup/FarManager` `3.0.6770.5088` (BSD-3) |
| `go1.27.5.windows-amd64.zip` | `79,174,232` B | `d32fac0b088b92c35df5c230fd5e8a71f3b68c5196c5c53dd349cbcb989e1847` | `go.dev/dl` `go1.27.5` (BSD-3) |
| `7z2606-extra.7z` | `1,758,340` B | `396c180f12d2247c24b0b1fcd482c6fc2a2700f61211ffede1061dd971f5e104` | `ip7z/7zip` `26.06` (PD/BSD) |
| `lazygit_0.68.0_windows_x86_64.zip` | `8,167,824` B | `b8268b59245b7c78267137000194ff23c9072c9d7797689b82f8c7f67e1687b8` | `jesseduffield/lazygit` `0.68.0` (MIT) |
| `putty.exe` | `1,706,136` B | `d01fdb5aae8f112526040a39b0bfb9e27d813003178645e65f8d1cfdb2a26c87` | PuTTY `0.85` (MIT) |
| `plink.exe` | `1,036,448` B | `969f36879d5716aa1a9811f43a6a6510e8f08372dbeb9695b810b9c776f39c75` | PuTTY `0.85` (MIT) |

### Key Extracted Binaries

| Binary | Size | SHA-256 | Static Imports |
| :--- | :---: | :--- | :---: |
| `Notepad3.exe` | `5,289,272` B | `92bc17ffc6300d7c73b4ca735f65e510dda7243a490cedef14385cf142d57a96` | `548/548` (`unsupported=0`) |
| `np3encrypt.exe` | `204,088` B | `5843aaa5ff32bbb80097b8518a9d5a4e8df11abbf947987bb54d71171cf6325e` | `74/74` (`unsupported=0`) |
| `minipath.exe` | `696,120` B | `2f9b2bb6d2a95f204addfac63621086ed1e5a78856b728a465e94406cfe8f5b9` | `385/385` (`unsupported=0`) |
| `Far.exe` | `5,544,448` B | `d6168e6a8bba87ddc368f520aea08cbb9b1c4c132273a7ce5e31757f59b07fe` | `399/442` (`hle_implemented=326`, runtime `0` errors) |
| `go.exe` | `17,671,168` B | `cd2b16395b939317e74e2237612ebd7a95cca6d423427f71905fb26341cdb109` | `48/48` (`unsupported=0`) |
| `gofmt.exe` | `3,394,048` B | `5258ef06520097f8ec3642de634d3b9a747af0c2d726bbb284a3667b191b756d` | `49/49` (`unsupported=0`) |
| `compile.exe` | `28,733,440` B | `30eb97681b42730d83e4534fe18ac6d14b28fea37f7896c02661b344a1bc3fc9` | `50/50` (`unresolved=0`) |
| `link.exe` | `7,597,568` B | `4ee60544c21046da5e7b643c931f932d03a3ef78c94484a32b4db2a7c6fbfac3` | `50/50` (`unresolved=0`) |
| `7za.exe` | `1,328,640` B | `dd3757f31c97e33776f2590317d4fb12f2da075db3dbb1e3f94d0f2a01d84ffa` | `145/145` (`unsupported=0`) |
| `lazygit.exe` | `22,562,304` B | `b2a057034723137bade5dcb0290e28af2aedf3c243495166374185aace4f7f49` | `50/50` (`unsupported=0`) |

## Live Run Results (Rebuilt `al-run`)

All passing runs recorded `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`.

| Workload | Exit | HLE Calls | Wall | Result |
| :--- | :---: | :---: | :---: | :--- |
| `Far.exe /?` | `0` | `2,154` | `640.25ms` | `Far Manager, version 3.0.6770.0 x64` usage |
| `Far.exe /h` | `0` | `2,155` | `399.62ms` | `Far Manager, version 3.0.6770.0 x64` usage |
| `Notepad3.exe --capture --max-frames 1` (WSLg) | `0` | `110,319` | `1870.07ms` | `986x1140`, `1,123,961` non-black px, PNG verified visually |
| `np3encrypt.exe ef` + `df` roundtrip | `0` | `89` / `78` | `355.01ms` / `272.38ms` | Byte-for-byte match |
| `go.exe version` | `0` | `631` | `555.83ms` | `go version go1.27.5 windows/amd64` |
| `go.exe list -f {{.Deps}} crypto/sha256` | `0` | `15,697` | `725.92ms` | Full stdlib dependency graph emitted |
| `7za.exe t archive.7z` | `0` | `2,837` | `494.16ms` | `Everything is Ok` (create/list/extract/zip also passed) |
| `7za.exe h -scrcSHA256 hello.txt` | `0` | `2,198` | `425.02ms` | Exact SHA-256 match |
| `lazygit.exe --version` | `0` | `565` | `491.76ms` | `version=0.68.0, os=windows, arch=amd64` |
| `plink.exe -V` | `0` | `1,547` | `390.08ms` | `plink: Release 0.85` |

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` clippy warnings, `1m 01s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings, `1m 17s`).
  - `cargo test -p al-hle -j 2 --lib win64_os_ext`: passed (`582 passed; 0 failed; 0 ignored; 10.85s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.06s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`8m 56s`).
- `xtask policy --root D:\AnotherLayer-wt-748`: passed (`1419` files scanned).
- `xtask devlog-check --root D:\AnotherLayer-wt-748`: run prior to commit.
