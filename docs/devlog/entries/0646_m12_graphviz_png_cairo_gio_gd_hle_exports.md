# Entry #646: M12 Graphviz 16.1.3 PNG via Cairo, GIO, and GD HLE Exports

**Date:** 2026-12-23
**Branch:** `entry646-m12-graphviz-png-cairo-gio-gd-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Entry #640 fixed `resolver.rs` so `pixman-1-0.dll` was no longer treated as Microsoft PIX, which uncovered the final 18 missing Linux HLE exports inside `crates/al-hle/src/win64_os_ext/` blocking `gvplugin_pango.dll` (`cairo-2.dll`, `gio-2.0-0.dll`) and `gvplugin_gd.dll` (`libgd.dll`).

This entry adds all 18 exports in a self-contained module (`crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs`) wired into `crates/al-hle/src/win64_os_ext/mod.rs`, and fixes an in-place overlap bug in `gui_apps_batch2.rs`'s `GetLongPathNameA` handler uncovered while running Graphviz with `PANGOCAIRO_BACKEND=fc`. Unmodified Graphviz 16.1.3 `dot.exe` now renders real, verified, non-blank PNG diagrams for `-Tpng`, `-Tpng:cairo`, and `-Tpng:gd` with `PANGOCAIRO_BACKEND=fc` (exit code 0).

Only files inside `crates/al-hle/src/win64_os_ext/` and this devlog entry were modified, with zero external crates added.

## Added Exports (`crates/al-hle/src/win64_os_ext/cli_batch25_ext.rs`)

- **`cairo-2.dll` (`gdi32.dll`, 11 exports):**
  - `ExtEscape`: validates `hdc` and non-negative buffer lengths, then returns `0` (unsupported escape) so callers like Cairo fall back to standard GDI calls.
  - `SetPolyFillMode`: tracks per-DC fill mode (`ALTERNATE = 1`, `WINDING = 2`) and returns the previous mode.
  - `BeginPath`, `CloseFigure`, `EndPath`, `FillPath`, `StrokePath`, `WidenPath`, `SelectClipPath`: tracks per-DC path brackets, closes subpaths, fills closed figures with the active DC brush via `gdi_raster::draw_polygon`, strokes subpaths with the active DC pen via `gdi_raster::draw_polyline` / `draw_line_thick`, and updates clip bounds for `SelectClipPath`.
  - `SetMiterLimit`: tracks per-DC miter limit (default `10.0`), writes the previous value to `old` when valid, and resets non-finite or `< 1.0` limits to `10.0` per the Win32 SDK.
  - `PolyBezierTo`: validates `cpt >= 3 && cpt % 3 == 0`, reads/updates the DC cursor via `godot_batch4::move_dc_cursor`, appends flattened cubic Bezier segments when a path bracket is open, or strokes directly via `gdi_raster::draw_poly_bezier` otherwise.
- **`gio-2.0-0.dll` (2 exports):**
  - `ucrtbase.dll` / `msvcrt.dll` `__stdio_common_vswscanf`: pure-Rust wide-string scanner supporting whitespace, literals, `%%`, suppression `*`, field widths, length modifiers (`hh`, `h`, `l`, `ll`, `I64`, `z`, `t`, `L`), integer/hex/octal/pointer/float conversions, wide/narrow `%s` and `%c`, `%n`, and `%[...]` scansets.
  - `shlwapi.dll` `#487`: forwards ordinal 487 (`SHLoadIndirectString`) to `godot_batch5::lookup_export("shlwapi.dll", "SHLoadIndirectString")` without modifying `resolver.rs`.
- **`libgd.dll` (5 exports):**
  - `ucrtbase.dll` / `msvcrt.dll` `_rmtmp`: returns `0` when no open temporary streams exist.
  - `msvcp140.dll`: `?bad@ios_base@std@@QEBA_NXZ` (reads `ios_base::_Mystate` at `+16`), `?gcount@?$basic_istream@DU?$char_traits@D@std@@@std@@QEBA_JXZ` (reads `_Chcount` at `+0x08`), `?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z`, and `?seekp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z`.

## Runtime Bug Fix (`crates/al-hle/src/win64_os_ext/gui_apps_batch2.rs`)

- Changed `hle_get_long_path_name_a` from `ptr::copy_nonoverlapping` to `ptr::copy`, because Win32 `GetLongPathNameA` explicitly allows in-place conversion when `lpsz_short_path == lpsz_long_path`. Previously, Rust's debug precondition check aborted `al-guest-worker` during Fontconfig initialization under `PANGOCAIRO_BACKEND=fc`.

## Live Graphviz 16.1.3 Verification (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w95_646/`)

Using cached Graphviz 16.1.3 under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w93_636/` with LF-normalized `config8` (restored identically from `config8.orig` via `trap` and verified with `cmp -s`):

### DLL Import Inspection (`al-run --exec <dll> --inspect-only --no-gpu`)
- `cairo-2.dll`: `handled=195/343 unresolved=148` (all 148 are sibling DLLs; 0 missing Linux HLE symbols; `pixman-1-0.dll stub=0 unresolved=51`; `GDI32.dll total=54 unresolved=0`).
- `gio-2.0-0.dll`: `handled=244/1037 unresolved=793` (all 793 are sibling DLLs; 0 missing Linux HLE symbols; `SHLWAPI.dll total=2 unresolved=0`).
- `libgd.dll`: `handled=107/217 unresolved=110` (all 110 are sibling DLLs; 0 missing Linux HLE symbols; `MSVCP140.dll total=12 unresolved=0`).

### End-to-End `dot.exe` Runs (`timeout 15s`, `--no-gpu`, `GVBINDIR=.`)
- With `PANGOCAIRO_BACKEND=fc`:
  - `dot.exe -v -Tpng`: exit code `0`, `sample_fc_png.png` (`113672` bytes, `1169x506`, 8-bit RGB, `245` unique sampled colors, non-blank, `wx_violations=0`, `hle_errors=0`, `rows_lost=0`, `live_com_leaked=0`). Visually inspected: crisp anti-aliased clusters, rounded nodes, spline arrows, and legible labels.
  - `dot.exe -v -Tpng:cairo`: exit code `0`, `sample_fc_png_cairo.png` (`113672` bytes, `1169x506`, 8-bit RGB, `245` unique sampled colors, non-blank).
  - `dot.exe -v -Tpng:gd`: exit code `0`, `sample_fc_png_gd.png` (`14401` bytes, `1169x506`, 8-bit palette color, `15` unique sampled colors, non-blank). Visually inspected: valid complete graph layout and labels rendered by `libgd.dll`.
- Default backend (without `PANGOCAIRO_BACKEND=fc`):
  - Both `gvplugin_pango.dll` and `gvplugin_gd.dll` now load and activate successfully, then abort at `DWriteFactory::GetGdiInterop failed with error code 80004001` (`E_NOTIMPL` in `crates/al-hle/src/dwrite_com.rs`, slot 17, outside this entry's file scope). Implementing `GetGdiInterop` in `dwrite_com.rs` is the clean follow-up needed for default Win32/DirectWrite Pango rendering without `PANGOCAIRO_BACKEND=fc`.

## Verification Summary

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -- -D warnings`: passed (0 code warnings; only exFAT hard-link cache notices).
  - `cargo test -p al-hle --lib cli_batch25_ext -q`: passed (`4 passed; 0 failed; 0 ignored`).
  - `cargo fmt --all -- --check`: passed.
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo build -p al-runtime --bin al-run -j 2`: passed.
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib -q`: passed (`1075 passed; 0 failed; 1 ignored`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed (`1 passed; 0 failed; 0 ignored`).
  - `cargo run -p xtask -- policy`: passed (`1248 files scanned`).
  - `cargo run -p xtask -- devlog-check`: passed (`48 progress/trace files validated`).
