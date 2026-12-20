# Entry 0387: M12 Human-Written C/C++/Go/Zig Wave 4 (Notepad3, Notepad4, zls, 7-Zip, jq, fzf)

Date: 2026-12-20
Branch: `entry387-m12-human-cpp-wave4-notepad3-notepad4-zls-sdl-imgui` (base `56c6950`)

## Summary

Wave 4 compatibility pass targeting established, human-written, permissive-license Windows C, C++, Go, and Zig software running natively on Linux x86_64 via `al-run` and WSLg Wayland (strictly CPU-only). Zero external crates were added and only `crates/al-hle/**`, `crates/al-runtime/**`, and this devlog were modified.

## Root Causes Fixed

1. **`ntdll.dll!Rtl*CriticalSection` returned `()` / `TRUE (1)` instead of `NTSTATUS STATUS_SUCCESS (0)` (`crates/al-runtime/src/linux64_exec.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`, `crates/al-runtime/src/export_forwarder.rs`)**
   - `zls.exe` 0.17.1 (Zig Language Server, MIT) calls `ntdll.dll!RtlEnterCriticalSection(peb->FastPebLock)` directly during startup and checks `test eax, eax; jne panic`. Because `hle_enter_crit_sec` returned `()`, leftover non-zero register state triggered a recursive panic and exit code 3.
   - Updated `hle_init_crit_sec`, `hle_enter_crit_sec`, `hle_leave_crit_sec`, and `hle_delete_crit_sec` to return `i32 = 0` (`STATUS_SUCCESS`), and added `hle_rtl_init_crit_sec_spin` and `hle_rtl_init_crit_sec_ex` returning `0` specifically for `ntdll.dll`.
   - Caught and fixed a resulting `pterm.exe` regression: `export_forwarder.rs` previously forwarded `KERNEL32.InitializeCriticalSectionAndSpinCount` and `KERNEL32.InitializeCriticalSectionEx` straight to `NTDLL.Rtl*`, which caused Win32 CRT callers expecting `BOOL TRUE (1)` to hit `__fastfail` (`int 0x29`). Removed those two incorrect forwarders so `kernel32.dll` returns `1` while `ntdll.dll` returns `0`.

2. **`GetObjectW` missed bitmaps tracked in `godot_msvcrt_gdi_final` (`crates/al-hle/src/win64_os_ext/godot_msvcrt_gdi_final.rs`, `crates/al-hle/src/win64_os_ext/godot_batch4.rs`)**
   - After resolving all 42 missing imports, `Notepad3.exe` 7.26.602.1 hit `SIGFPE` (`idiv %r14d`) on `bm.bmHeight == 0` right after calling `GetObjectW(hbitmap, 0x20, &bm)` on a bitmap handle (`0x47460001`).
   - Added `GodotMsvcrtGdiFinalState::query_bitmap_object` returning the Win64 32-byte `BITMAP` struct and wired it into `hle_gdi32_get_object_w`.

3. **Toolbar button overflow when strip height `< 18px` (`crates/al-hle/src/win64_os_ext/gdi_raster.rs`)**
   - `DialogControlKind::Toolbar` clamped button size up to `14px` even for thin toolbar strips, letting buttons bleed onto the menu bar and editor border in `Notepad4.exe`. Guarded button drawing with `if h < 18 { return; }`.

4. **Missing Win32/Shell/UxTheme/C++ exports (`crates/al-hle/src/win64_os_ext/human_cpp_batch4.rs`, `crates/al-hle/src/win64_os_ext/mod.rs`, `crates/al-hle/src/resolver.rs`, `crates/al-runtime/src/linux64_exec/symbol_table.rs`)**
   - Implemented 82 new exports in `human_cpp_batch4.rs` (84 new `PRE_EMIT_HLE_CATALOG` entries including the two `msvcrt.dll` aliases to existing `__CxxFrameHandler3` and `_CxxThrowException`) across `advapi32.dll` (`IsTextUnicode`), `api-ms-win-core-path-l1-1-0.dll` / `kernel32.dll` (`PathCchRemoveExtension`), `comctl32.dll` (`CreateMappedBitmap`, `ImageList_GetIcon`, `ImageList_Draw`, `InitMUILanguage`, `CreateStatusWindowW`), `gdi32.dll` (`SetDIBits`, `SelectClipRgn`), `kernel32.dll` (`GetSystemDefaultUILanguage`, `SetThreadUILanguage`, `lstrcmpiA`, `lstrcpyW`, `lstrcpynW`, `GetStringTypeExW`, `GetPrivateProfileSectionNamesW`, `GetPrivateProfileSectionW`, `WritePrivateProfileSectionW`, `DosDateTimeToFileTime`, `FileTimeToDosDateTime`, `MoveFileWithProgressW`, `SetFileApisToOEM`), `msvcrt.dll` (`??1type_info@@UEAA@XZ`, `?terminate@@YAXXZ`, plus aliases to existing `__CxxFrameHandler3` and `_CxxThrowException`), `shell32.dll` (`SHGetNewLinkInfoW`, `SHCreateDirectoryExW`, `SHGetDataFromIDListW`), `shlwapi.dll` (27 string, path, byte-size, `StrRetToBufW`, and `UrlCreateFromPathW` helpers), `user32.dll` (17 character, rect, dialog, combo box, menu, and `wvsprintfW` helpers), and `uxtheme.dll` (9 buffered paint, animation, and theme text helpers backed by `GdiFramebufferStore`).
   - Added ordinal mappings in `resolver.rs` for `comctl32` (`#8`, `#381`, `#410`, `#411`, `#412`, `#413`), `shell32` (`#180`), `shlwapi` (`#157`), and `oleaut32` (`#10`, `#149`).

## Live Wayland Verification & Visual Captures

All listed PNG captures were visually inspected via `read_file`. Dimensions, byte sizes, and SHA-256 prefixes were computed from the captured files:

| App | Version / Stack | License | Status | Capture | Dims & Hash |
| --- | --- | --- | --- | --- | --- |
| `Notepad4.exe` | v26.12r6496 (C/C++ Win32 + Scintilla) | BSD-3-Clause | PASS (53/53 imports resolved; live Wayland GDI, title `Untitled - Notepad4`, 8 menu items, Scintilla gutter `1 |`) | `notepad4_w4b.png` | `1054x1098`, 3,473,302 B, `b5f7c6d94197ff69` |
| `Notepad3.exe` | 7.26.602.1 (C/C++ Win32 + Scintilla) | BSD-3-Clause | PASS (42/42 imports resolved; SIGFPE fixed; live Wayland GDI, title `Untitled - Notepad3`, 7 menu items, `Ready` status bar) | `notepad3_w4.png` | `986x1140`, 3,373,583 B, `bb9ac903ab3ecfaa` |
| `zls.exe` | 0.17.1 (Zig Language Server) | MIT | PASS (`--version`, `--help`, and `env` all `exit_code=0`, 19-24ms, 114 `ntdll.dll` calls) | CLI | n/a |
| `7za.exe` | 26.06 x64 (C++ standalone archiver) | LGPL-2.1 / BSD-3-Clause | PASS (`i` lists 7z, Cab, bzip2, gzip, lzma, tar, xz, zip, zstd, Hash, BCJ2/BCJ/ARM/etc.) | CLI | n/a |
| `7z.exe` | 26.06 x64 (C++ archiver) | LGPL-2.1 / BSD-3-Clause | PASS (`i`, `exit_code=0`, 10.29ms; `7z.dll` codec load reported `0x8007007F`) | CLI | n/a |
| `jq.exe` | 1.8.1 (C JSON processor) | MIT | PASS (`--version`, `exit_code=0`, 217 imports, 9.37ms) | CLI | n/a |
| `fzf.exe` | 0.76.0 (`96b2a980`, Go fuzzy finder) | MIT | PASS (`--version`, `exit_code=0`, 48 imports, 25,666 relocs, 21.01ms) | CLI | n/a |
| `np3encrypt.exe` | Notepad3 helper CLI (C) | BSD-3-Clause | PASS (prints full usage text, 74 imports, 7.00ms, `exit_code=1` on `--help`) | CLI | n/a |
| `SciTE.exe` | 5.5.2 (C++ Win32 + Scintilla) | Scintilla/SciTE Permissive (HPND) | Regression PASS (byte-identical to Wave 3) | `scite_w4.png` | `582x790`, 1,380,303 B, `c0bf2ab358131d31` |
| `putty.exe` | 0.85 (C Win32) | MIT | Regression PASS (byte-identical to Wave 3) | `putty_w4.png` | `531x540`, 860,893 B, `5d26e9fc902f8868` |
| `pterm.exe` | 0.85 (C Win32) | MIT | Regression PASS (fixed `__fastfail`; byte-identical About dialog + creates main `pterm` window `825x508`) | `pterm_w4.png` | `480x272`, 392,045 B, `91bed60735cada4e` |
| `rfxgen.exe` | v5.0 (C Raylib/Raygui + miniaudio) | zlib | Regression PASS (byte-identical to Wave 3) | `rfxgen_w4.wgl.png` | `642x605`, 1,165,988 B, `b49d19ed002eb754` |
| `tic80.exe` | 1.4.1 (C/D3D11 to Vulkan) | MIT | Regression PASS (31 Wayland swapchain frames, `non_black_px=589824`) | `tic80_w4.png` | `1024x576`, 37,172 B, `046389915f559eea` |

## Remaining Documented Gaps

- `Notepad3.exe`: renders live with 7 menus and `Ready` status bar, while its `Scintilla` child stayed `0x0` in the 6s capture window (`ToolbarWindow32`/`ReBarWindow32`/`msctls_statusbar32` layout follow-up).
- `pterm.exe`: `About PuTTY` edit box body text remains empty (deferred).
- `7z.exe`: `7z.dll` codec load reported `0x8007007F` (standalone `7za.exe` works with built-in formats/codecs).
- `7zFM.exe` 26.06: 17 unresolved imports (`Lsa*`, `COMCTL32!#17`, `CreateToolbarEx`, `PropertySheetW`, `GetUserDefaultLangID`, `SHGetSpecialFolderLocation`, `LoadBitmapW`, plus `7z` common exports).
- `matepath.exe`: 11 unresolved imports (`Dde*`, `PropertySheetW`, `GetClipRgn`, `SHGetKnownFolderIDList`, `PathIsSameRootW`).
- `minipath.exe`: 19 unresolved imports (`Dde*`, `PathCch*`, `PropertySheetW`, `EnumFontsW`, `lstrcmpiW`, `SetThreadPreferredUILanguages`, `SHGetSpecialFolderLocation`, `PathIsSameRootW`, `StrCpyNW`).
- `CactusViewer.exe`: stayed alive in timeout loop (`RC=124`) without emitting a capture within 5s.

## Checks Executed (WSL, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-hle`)

- `cargo fmt --check`: PASS (`FMT_RC=0`)
- `cargo clippy -p al-hle -p al-runtime --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `cargo test -p al-hle pre_emit_hle_catalog_has_no_duplicates` and `cargo test -p al-runtime pre_emit_hle_catalog_has_no_duplicates`: PASS (`DUP_RC=0`)
- `cargo test -p al-hle`: PASS (`HLE_RC=0`, 818 unit + 16 + 8 + 7 + 8 + 8 + 1 + 4 passed, 0 failed, 1 ignored)
- `cargo test -p al-runtime`: PASS (`RT_RC=0`, 199 unit + 11 + 2 + 6 + 4 + 1 + 2 + 1 + 2 passed, 0 failed, 2 ignored)
