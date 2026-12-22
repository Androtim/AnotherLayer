# Entry #633: M13 Integrated Direct2D + DirectWrite + WIC Desktop UI Card Pipeline

**Date:** 2026-12-22
**Branch:** `entry633-m13-d2d1-dwrite-wic-integrated-ui-card-pipeline`
**Milestone:** M13 (Desktop Graphics, Text & Imaging)

## Summary

Built and ran an integrated Win64 C++ desktop UI rendering app (`m13_ui_card_pipeline.exe`) that combines Direct2D, DirectWrite, and WIC in a single end-to-end export pipeline:

1. Allocates a `640x400` `32bppPBGRA` `IWICBitmap` and creates a Direct2D WIC bitmap render target (`CreateWicBitmapRenderTarget`).
2. Draws a light-mode desktop UI card using linear and radial gradient brushes, rounded rectangles, drop shadow, dashed strokes (`D2D1_DASH_STYLE_DASH`), and custom `ID2D1PathGeometry` cubic Bezier curves (`AddBezier`).
3. Renders multi-style DirectWrite typography via `IDWriteTextLayout` and `DrawTextLayout`: bold heading, word-wrapped 3-line body paragraph with `SetFontWeight`/`SetFontSize`/`SetDrawingEffect` inline spans, `GetMetrics` verification, and a single-line caption trimmed with an ellipsis sign (`CreateEllipsisTrimmingSign` + `SetTrimming`).
4. Renders an offscreen `128x32` pill badge with `CreateCompatibleRenderTarget` (`ID2D1BitmapRenderTarget`) and composites it back onto the main card with `DrawBitmap`.
5. Saves the final `640x400` image to disk through `IWICStream::InitializeFromFilename(GENERIC_WRITE)` and `IWICImagingFactory::CreateEncoder(GUID_ContainerFormatPng)`.

Running the app immediately surfaced two missing pieces in `crates/al-hle/src/wic_com.rs`, both fixed in this entry:

- `IWICImagingFactory::CreateBitmap` (vtable slot 17) and `IWICBitmap::Lock` (vtable slot 8) were `E_NOTIMPL` stubs.
- `IWICStream::InitializeFromFilename` ignored `dwDesiredAccess` and always called `std::fs::read`, so opening a new output file with `GENERIC_WRITE` failed with `0x80070002`, and stream writes were never flushed to disk.

With both fixes in place, `m13_ui_card_pipeline.exe` passed **51/51** checks with `exit_code=0`, `hle_errors=0`, `unresolved=0`, and `live_com_leaked=0`, saving a crisp `640x400` PNG (`1,024,543` bytes).

Zero external crates were added. Only `crates/al-hle/src/wic_com.rs` and this devlog entry were modified.

## Changes (`crates/al-hle/src/wic_com.rs`)

- Added `IID_IWIC_BITMAP_LOCK`, `WIC_BITMAP_LOCK_READ`, and `WIC_BITMAP_LOCK_WRITE`.
- Replaced `WicPayload::Bitmap(Arc<DecodedImage>)` with `WicPayload::Bitmap(Arc<WicBitmapState>)` so bitmaps support mutable pixel writeback and `SetResolution` / `GetResolution` updates behind a `Mutex`.
- Implemented `IWICImagingFactory::CreateBitmap` (vtable slot 17) with cache option validation, format lookup, and bounded dimension/buffer checks.
- Implemented `IWICBitmap::Lock` (vtable slot 8) returning an `IWICBitmapLock` COM object (`GetSize`, `GetStride`, `GetDataPointer`, `GetPixelFormat`). Write locks use a staging buffer that commits back to the parent bitmap via `Arc::make_mut` on unlock (`Drop`), avoiding aliasing risk while staying safe across threads.
- Updated `IWICBitmap::SetResolution` to validate finite positive DPI values and store them in `WicBitmapInner`.
- Updated `WicStreamInner` with `write_path: Option<PathBuf>` and `dirty: bool`. `wic_stream_init_from_filename` now honors `GENERIC_WRITE` (checking the VFS-resolved parent directory exists and starting empty or loading existing bytes when `GENERIC_READ` is also set). `wic_stream_write` and `wic_stream_set_size` mark the stream dirty, `wic_stream_commit` flushes immediately, and `Drop` for `WicStreamState` auto-flushes dirty streams so callers that release right after `IWICBitmapEncoder::Commit` still persist the output file.
- Added headless-CI-safe unit test `entry633_create_bitmap_lock_and_stream_write` (using isolated local `WicState::new()` instances) verifying `CreateBitmap`, `SetResolution`/`GetResolution`, sub-rect `Lock` writeback via `CopyPixels`, invalid lock/option rejection, `IWICStream::InitializeFromFilename(GENERIC_WRITE)` + `Write` + `Commit`, and zero leaked WIC COM objects.

## Live Test & Visual Inspection

- **App & artifacts:** `/mnt/d/AnotherLayer-cache/wsl-test-apps/w92_633/`
  - Source: `src/m13_ui_card_pipeline.cpp` (compiled with Zig 0.15.2 `x86_64-windows-gnu` C++17)
  - Output PNG: `captures/ui_card_640x400.png` (`640x400`, `1,024,543` bytes)
  - Log: `captures/m13_ui_card_pipeline.log`
- **Results:**
  - `SUMMARY: pass=51 fail=0`
  - `exit_code=0 (crt_exit)`, `hle_calls=63`, `hle_errors=0`, `unresolved=0`, `rows_lost=0`, `live_com_leaked=0`, `wall=485.26ms`
  - `body metrics: w=507.1 h=53.5 lines=3`
  - `caption metrics: w=318.1 h=14.0 lines=1`
- **Visual check:** Inspected `captures/ui_card_640x400.png` directly. Confirmed clean light-mode card layout, smooth linear and radial gradients, rounded rectangle borders and shadow, legible bold heading, word-wrapped body text with larger bold teal `Direct2D` and blue `DirectWrite` spans, working ellipsis truncation (`...and offscre...`), sharp dashed grid lines, smooth filled and stroked Bezier curve with anchor circles, and crisp centered offscreen `VERIFIED UI` badge with zero garbled glyphs or clipping artifacts.
