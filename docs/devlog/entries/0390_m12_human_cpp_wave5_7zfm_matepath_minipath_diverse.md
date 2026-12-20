# Entry 0390: M12 Human-Written C/C++/Go/Zig Wave 5 (7zFM, 7z.dll, matepath, minipath, ninja, sqlite3, esbuild)

Date: 2026-12-20
Branch: `entry390-m12-human-cpp-wave5-7zfm-matepath-minipath-diverse` (base `a2647e7`)

## Summary

Wave 5 compatibility pass targeting established, human-written, permissive-license Windows C, C++, Go, and Zig software running natively on Linux x86_64 via `al-run` and WSLg Wayland (strictly CPU-only). Zero external crates were added and only `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were modified.

## Root Causes Fixed

1. **`7z.dll` codec load error `0x8007007F` (`crates/al-hle/src/resolver.rs`)**
   - `7z.exe` 26.06 failed to load `T:\7z.dll` with `ERROR_PROC_NOT_FOUND` (`0x8007007F`) because `OLEAUT32.dll!#150` (`SysAllocStringByteLen`) had no ordinal mapping in `resolver.rs` even though `SysAllocStringByteLen` was already implemented in `al-runtime`.
   - Added `("oleaut32", 150) => Some("SysAllocStringByteLen")` and `("comctl32", 17) => Some("InitCommonControls")` in `resolver.rs`.
   - `7z.exe i` now loads `T:\7z.dll` cleanly and enumerates all built-in formats, codecs (LZMA/LZMA2/BZip2/Deflate/Deflate64/PPMD/Rar1-5/7zAES/AES256CBC), and hashers (CRC32/CRC64/MD5/SHA1/SHA256/SHA3-256/SHA384/SHA512/XXH64/BLAKE2sp) with `exit_code=0`.

2. **Missing Win32/LSA/PathCch/COMCTL32/GDI32/SHELL32/SHLWAPI/DDEML exports (`crates/al-hle/src/win64_os_ext/human_cpp_batch5.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Implemented 26 new pure-Rust exports in `human_cpp_batch5.rs` (and registered all 26 in `PRE_EMIT_HLE_CATALOG`):
     - `advapi32.dll`: `LsaOpenPolicy`, `LsaClose`, `LsaAddAccountRights`
     - `api-ms-win-core-path-l1-1-0.dll` (`kernelbase.dll`/`kernel32.dll`): `PathCchAddBackslash`, `PathCchAppend`, `PathCchCanonicalize`, `PathCchRenameExtension`
     - `comctl32.dll`: `CreateToolbarEx`, `PropertySheetW`
     - `gdi32.dll`: `GetClipRgn`, `EnumFontsW`
     - `kernel32.dll`: `GetUserDefaultLangID`, `lstrcmpiW`, `SetThreadPreferredUILanguages`
     - `shell32.dll`: `SHGetSpecialFolderLocation`, `SHGetKnownFolderIDList` (returning valid PIDLs backed by `hle_il_create_from_path_w` / `CoTaskMemAlloc`)
     - `shlwapi.dll`: `PathIsSameRootW`, `StrCpyNW`
     - `user32.dll`: `LoadBitmapW`, `DdeInitializeW`, `DdeUninitialize`, `DdeCreateStringHandleW`, `DdeFreeStringHandle`, `DdeConnect`, `DdeDisconnect`, `DdeClientTransaction`

3. **`GetObjectW` left `BITMAP.bmBits` null (`crates/al-hle/src/win64_os_ext/godot_msvcrt_gdi_final.rs`)**
   - After resolving all imports, `matepath.exe` crashed at `matepath.exe+0xb510` (`movdqu xmm2, [rax]`) right after calling `GetObjectW(hbm, 32, &bm)` on a 32-bpp tracked bitmap because bytes `24..32` (`bmBits`) were always left as zero.
   - Populated `bmBits` with `b.pixels.as_ptr()` in `GodotMsvcrtGdiFinalState::query_bitmap_object` when pixel storage is non-empty.

4. **Null `IShellFolder::Release()` crash in `matepath.exe` and `minipath.exe` (`crates/al-hle/src/win64_os_ext/human_cpp_batch5.rs`, `crates/al-hle/src/win64_os_ext/gui_apps_batch6.rs`)**
   - Both `matepath.exe` (`+0xb092`) and `minipath.exe` (`+0x1e692`) call `pDesktop->Release()` in their cleanup block even when `SHGetDesktopFolder(&pDesktop)` returns failure.
   - Added a minimal sandboxed COM `IShellFolder` and empty `IEnumIDList` vtable (`create_stub_desktop_folder`) returning `S_OK`, and wired `hle_sh_get_desktop_folder` in `gui_apps_batch6.rs` to use it (updating the unit test assertion accordingly).

5. **`SetWindowPlacement` did not mark windows dirty for Wayland painting (`crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - `7zFM.exe` 26.06 creates `7-Zip::FM` (`1280x720`) without `WS_VISIBLE` and displays it via `GetWindowPlacement` + `SetWindowPlacement` rather than `ShowWindow`. Because `dirty_paint_hwnds` was only updated inside `hle_show_window`, `7zFM.exe` sat in `GetMessageW` without ever receiving `WM_PAINT`.
   - Wrapped `SetWindowPlacement` in `symbol_table.rs` (`hle_set_window_placement_entry390`) to sync `note_window_visibility` and `dirty_paint_hwnds` just like `hle_show_window`.

6. **Real child HWNDs and standard Win32 common-control layout/messages (`crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Routed `CreateStatusWindowW` and `CreateToolbarEx` through `hle_create_window_ex_w` so `msctls_statusbar32` and `ToolbarWindow32` controls get real child HWNDs (fixing `7zFM.exe`'s `ComboBoxEx32` parent and status bar text updates).
   - Handled standard `RB_SETBARINFO`/`SB_SETPARTS` (`0x0404`), `SB_GETPARTS` (`0x0406`), `SB_GETBORDERS` (`0x0407`), `RB_INSERTBANDW`/`SB_GETRECT` (`0x040A`), `SB_SETTEXTW` (`0x040B`), `RB_GETBANDCOUNT`/`RB_GETROWCOUNT` (`0x040C`/`0x040D`), `RB_GETROWHEIGHT`/`RB_GETBARHEIGHT` (`0x040E`/`0x041B`), `TB_BUTTONCOUNT` (`0x0418`), `TB_GETITEMRECT` (`0x041D`), `TB_GETROWS` (`0x0428`), `TB_GETBUTTONSIZE` (`0x043A`), `TB_ADDBUTTONSW` (`0x0444`), `TB_GETMAXSIZE` (`0x0453`/`0x0456`), and `CB_GETITEMHEIGHT` (`0x0154`).
   - Returned default Win32 chrome heights (`28px` toolbar/rebar, `22px` status bar, `24px` closed combo box) in `hle_get_client_rect` and docked unmeasured top/bottom strips cleanly in `collect_toplevel_controls_recursive`, plus recursed into `7-Zip::Panel` containers.
   - `Notepad3.exe`, `Notepad4.exe`, `7zFM.exe`, `matepath.exe`, and `minipath.exe` now render docked 28px toolbars and live sunken 22px bottom status bars (`"Text Files"`, `"0 / 4 object(s) selected"`, `"0 Object(s)"`).

## Live Wayland Verification & Visual Captures

All listed PNG captures were visually inspected via `read_file`. Dimensions, byte sizes, and SHA-256 prefixes were computed directly from the captured files:

| App | Version / Stack | License | Status | Capture | Dims & Hash |
| --- | --- | --- | --- | --- | --- |
| `7zFM.exe` | 26.06 x64 (C++ native Win32) | LGPL-2.1 / BSD-3-Clause | PASS (all imports resolved; live Wayland GDI, title `7-Zip`, 6 menus, toolbar, white `SysListView32`, bottom status bar `0 / 4 object(s) selected`) | `7zfm_w5.png` | `1286x770`, 2,971,723 B, `af8b7128194eb0fc` |
| `7z.exe` | 26.06 x64 (C++ archiver + `7z.dll`) | LGPL-2.1 / BSD-3-Clause | PASS (`i` loads `T:\7z.dll`, lists all formats, codecs, hashers; `exit_code=0`, 8,344 HLE calls, 38.30ms) | CLI | n/a |
| `matepath.exe` | v26.12r6496 (C/C++ Win32) | BSD-3-Clause | PASS (all imports resolved; `bmBits` and `IShellFolder` crashes fixed; live Wayland GDI, title `D:\`, toolbar, bottom status bar) | `matepath_w5d.png` | `278x670`, 559,558 B, `4462446bafcd11bf` |
| `minipath.exe` | 7.26.602.1 (C/C++ Win32) | BSD-3-Clause | PASS (all imports resolved; `IShellFolder` crash fixed; live Wayland GDI, title `Favorites - [T:\]`, toolbar, bottom status bar `0 Object(s)`) | `minipath_w5d.png` | `278x670`, 559,558 B, `fd65c4ac4c9600fc` |
| `Notepad3.exe` | 7.26.602.1 (C/C++ Win32 + Scintilla) | BSD-3-Clause | PASS (chrome fixed: 7 menus, docked 28px toolbar, live bottom status bar `Text Files`; `Scintilla` child resized to `980x1088` while hidden by guest `ShowWindow(SW_HIDE)`) | `notepad3_w5d.png` | `986x1140`, 3,373,583 B, `f77165c157e5cf4f` |
| `Notepad4.exe` | v26.12r6496 (C/C++ Win32 + Scintilla) | BSD-3-Clause | PASS (improved: 8 menus, docked 28px toolbar, `1048x1025` Scintilla gutter `1 |`, docked 22px bottom status bar) | `notepad4_w5d.png` | `1054x1098`, 3,473,302 B, `b94c2cbe1416bb64` |
| `ninja.exe` | 1.13.2 (C++ build tool) | Apache-2.0 | PASS (`--version`, `exit_code=0`, 136/136 imports, 10.48ms) | CLI | n/a |
| `sqlite3.exe` | 3.55.0 (C database CLI) | Public Domain | PASS (`--version`, `exit_code=0`, 147/147 imports, 20.80ms) | CLI | n/a |
| `sqldiff.exe` | 3.55.0 (C database diff CLI) | Public Domain | PASS (`--help`, `exit_code=0`, 129/129 imports) | CLI | n/a |
| `esbuild.exe` | 0.28.2 (Go bundler) | MIT | PASS (`--version`, `exit_code=0`, 50/50 imports, 50,660 relocs, 35.85ms) | CLI | n/a |
| `SciTE.exe` | 5.5.2 (C++ Win32 + Scintilla) | Scintilla/SciTE Permissive (HPND) | Regression PASS (byte-identical to Wave 4) | `scite_w5.png` | `582x790`, 1,380,303 B, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | MIT | Regression PASS (byte-identical to Wave 4) | `putty_w5.png` | `531x540`, 860,893 B, `5d26e9fc902f8868` |
| `pterm.exe` | 0.85 (C Win32) | MIT | Regression PASS (byte-identical to Wave 4) | `pterm_w5.png` | `480x272`, 392,045 B, `91bed60735cada4e` |
| `rfxgen.exe` | v5.0 (C Raylib/Raygui + miniaudio) | zlib | Regression PASS (byte-identical to Wave 4) | `rfxgen_w5.wgl.png` | `642x605`, 1,165,988 B, `b49d19ed002eb754` |
| `tic80.exe` | 1.4.1 (C/D3D11 to Vulkan) | MIT | Regression PASS (byte-identical to Wave 4, 31 frames, `non_black_px=589824`) | `tic80_w5.png` | `1024x576`, 37,172 B, `046389915f559eeabb` |
| `zls.exe` | 0.17.1 (Zig Language Server) | MIT | Regression PASS (`--version` and `env` both `exit_code=0`, 22.70ms) | CLI | n/a |

## Remaining Documented Gaps

- `Notepad3.exe`: toolbar, menus, and live bottom status bar (`Text Files`) are fixed and `Scintilla` is resized to `980x1088`, but `Notepad3` explicitly calls `ShowWindow(Scintilla, SW_HIDE)` during startup and does not un-hide it within the 8s headless window.
- `pterm.exe`: `About PuTTY` edit box body text remains empty (deferred).
- `matepath.exe` / `minipath.exe`: live title, toolbar, and bottom status bar render cleanly; `SysListView32` contents remain empty because `SHGetDesktopFolder` returns a minimal empty `IEnumIDList` stub.

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS (`FMT_RC=0`)
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (`CLIPPY_RC=0`, 0 warnings, 0 errors)
- `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`DUP_RC=0`)
- `cargo test -p al-hle`: PASS (`HLE_RC=0`, 820 unit + 16 + 8 + 7 + 8 + 8 + 1 + 4 passed, 0 failed, 1 ignored)
- `cargo test -p al-runtime`: PASS (`RT_RC=0`, 199 unit + 11 + 2 + 6 + 4 + 1 + 2 + 1 + 2 passed, 0 failed, 2 ignored)
