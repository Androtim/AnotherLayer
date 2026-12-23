# Entry #640: M12 Fix `resolver.rs` Misclassifying `pixman-1-0.dll` as Microsoft PIX and Re-Test Graphviz `dot.exe -Tpng`

**Date:** 2026-12-23
**Branch:** `entry640-m12-fix-pixman-resolver-misclassification-and-graphviz-png`
**Milestone:** M12 (App Compatibility)

## Summary

In Entry #636, Graphviz 16.1.3 (`dot.exe`) ran cleanly for `-Tsvg`, `-Tjson`, and `-Tps`, while `-Tpng` was blocked because `crates/al-hle/src/resolver.rs` matched `module_stem.starts_with("pix")` and falsely classified `pixman-1-0.dll` as Microsoft PIX (`HleStubbed`). That stubbed all `51` `pixman-1-0.dll` imports of `cairo-2.dll`.

This entry narrows the PIX DLL matching rules in `crates/al-hle/src/resolver.rs` behind a single helper, `is_microsoft_pix_dll`, adds targeted unit tests, and re-runs unmodified Graphviz 16.1.3 `dot.exe -Tpng` under `al-run --exec --no-gpu`. Only `crates/al-hle/src/resolver.rs` and this devlog entry were touched, with zero external crates added.

## Resolver Fix (`crates/al-hle/src/resolver.rs`)

- Added `is_microsoft_pix_dll(module_stem: &str) -> bool`:
  - Matches exact `pix`, `pix32`, `pix64`, plus prefixes `pixeventruntime` and `winpix`.
  - No longer matches `pixman-1-0`, `pixman`, `pixmap`, or other unrelated third-party `pix*` libraries.
- Replaced both broad `module_stem.starts_with("pix") || module_stem.starts_with("winpix")` checks in `classify_gdk_symbol_by_prefix` and `is_gdk_or_dx_dll` with `is_microsoft_pix_dll(module_stem)`.
- Left symbol-name prefix `name.starts_with("PIX")` unchanged so Microsoft PIX uppercase event entrypoints continue to classify cleanly while lowercase `pixman_*` symbols are unaffected.
- Added unit test `pixman_is_not_misclassified_as_microsoft_pix` covering:
  - Non-PIX third-party DLLs (`pixman-1-0.dll`, `pixman.dll`, `pixmap.dll`) classify as `ImportResolution::Unsupported` (not `HleStubbed`), allowing normal dynamic sibling DLL loading.
  - Genuine Microsoft PIX DLLs (`WinPixEventRuntime.dll`, `WinPixEventRuntime_UAP.dll`, `pixeventruntime.dll`, `pix32.dll`, `pix64.dll`, `pix.dll`) continue to classify as `ImportResolution::HleStubbed`.

## Live Re-Verification (`dot.exe -Tpng`)

Reused Graphviz 16.1.3 under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w93_636/` with LF-normalized `config8` (restored from `config8.orig` after each run) and `GVBINDIR=.`, storing scripts, traces, and outputs under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w94_640/`.

### Confirmed Fixed
- `al-run --exec cairo-2.dll --inspect-only --no-gpu` now reports:
  - `pixman-1-0.dll total=51 hle=0 host=0 stub=0 unresolved=51` (previously `stub=51`, no longer misclassified as Microsoft PIX).
  - `MSIMG32.dll total=2 hle=0 host=2 stub=0 unresolved=0`.
- `al-run --exec pixman-1-0.dll --inspect-only --no-gpu` reports `handled=47/47 unresolved=0`.

### Secondary Blockers Outside `resolver.rs` (Left Untouched Per Scope)
Running `dot.exe -v -Tpng`, `-Tpng:cairo`, and `-Tpng:gd` still exited with code `1` (`Format: "png" not recognized`) because `gvplugin_pango.dll` and `gvplugin_gd.dll` failed to load (`Could not load ".\gvplugin_pango.dll"` / `".\gvplugin_gd.dll"`). No `sample.png` was produced.

Inspecting all 18 DLLs across the `gvplugin_pango.dll` and `gvplugin_gd.dll` dependency tree showed that 15 have zero missing Linux HLE symbols, while 3 DLLs still have missing symbols inside `win64_os_ext/`:
- **`cairo-2.dll`**: `11` missing Linux HLE symbols (`148` sibling-DLL unresolved vs `159` Linux HLE unresolved).
- **`gio-2.0-0.dll`**: `2` missing Linux HLE symbols (`793` sibling-DLL unresolved vs `795` Linux HLE unresolved; sample includes `api-ms-win-crt-stdio-l1-1-0.dll!__stdio_common_vswscanf`).
- **`libgd.dll`**: `5` missing Linux HLE symbols (`110` sibling-DLL unresolved vs `115` Linux HLE unresolved; sample includes `api-ms-win-crt-stdio-l1-1-0.dll!_rmtmp`).

Note: `gvplugin_gdiplus.dll` remains blocked by the `13` missing `gdiplus.dll` imports and `GDI32.dll!EnumFontFamiliesExA` already documented in Entry #636.

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices)
  - `cargo test -p al-hle --lib resolver -q`: passed (`21 passed; 0 failed; 0 ignored`)
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo build -p al-runtime --bin al-run -j 2`: passed
  - `cargo fmt --all -- --check`: passed
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings)
  - `cargo test -p al-hle --lib -q`: passed (`1071 passed; 0 failed; 1 ignored`)
  - `cargo run -p xtask -- policy`: passed
  - `cargo run -p xtask -- devlog-check`: passed
