# Entry #609: M13 Windows `wic_com` Clippy Fix, WIC `BitmapClipper`/`FlipRotator`/`WriteSource`, and Direct2D Layer/Stroke Verification

**Date:** 2026-12-22
**Branch:** `entry609-m13-wic-clippy-clipper-fliprotator-and-d2d1-layers`
**Crates touched:** `al-hle` (`crates/al-hle/src/wic_com.rs`)

## Summary

Fixed the Windows `1.98.1` `clippy::needless_range_loop` lint in `crates/al-hle/src/wic_com.rs`, implemented `IWICBitmapClipper` and `IWICBitmapFlipRotator` COM objects (both previously returning `E_NOTIMPL`), fixed `IWICBitmapFrameEncode::WriteSource` to accept scaler/clipper/flip-rotator sources, and verified both WIC transforms and Direct2D `ID2D1StrokeStyle`/`ID2D1Layer` rendering with real Win64 C++ test apps under `al-run`.

## Changes

- **Fixed Windows `1.98.1` clippy lint and MSRV `1.80.0` compatibility (`crates/al-hle/src/wic_com.rs`):**
  - Replaced the indexed channel loops in `DecodedImage::scale` (Fant downscale path) with slice iterators (`zip`), removing the `clippy::needless_range_loop` error reported on Windows `1.98.1`.
  - Used `Option::checked_add(...).map_or(true, ...)` instead of `is_none_or` to stay compatible with Rust `1.80.0`.
- **Implemented `IWICBitmapClipper` and `IWICBitmapFlipRotator` (`crates/al-hle/src/wic_com.rs`):**
  - Added `IID_IWIC_BITMAP_CLIPPER` (`E4FBCF03-223D-4E81-9333-D635556DD1B5`), `IID_IWIC_BITMAP_FLIP_ROTATOR` (`5009834F-2D6A-41CE-9E1B-17C5AFF7A782`), and `WICBitmapTransformOptions` constants (`Rotate0/90/180/270`, `FlipHorizontal`, `FlipVertical`).
  - Added `DecodedImage::clip` and `DecodedImage::flip_rotate` (bounds-checked, overflow-safe, rotating clockwise first then applying horizontal/vertical flips).
  - Wired `CreateBitmapClipper` (factory vtable slot 12) and `CreateBitmapFlipRotator` (factory vtable slot 13), added `clipper_vtable` / `flip_rotator_vtable`, updated `QueryInterface` and `image_and_dpi_of_source`, and enforced `WINCODEC_ERR_WRONGSTATE` on double-initialization.
  - Added unit test `wic_com::tests::wic_com_clipper_and_flip_rotator_chain` holding `lock_global_os_ext_for_test()`.
- **Fixed `IWICBitmapFrameEncode::WriteSource` for transform chains (`crates/al-hle/src/wic_com.rs`):**
  - Replaced the duplicated payload match in `read_bitmap_source` with a single call to `image_of_source(obj)`, fixing `E_NOINTERFACE` (`0x80004002`) when encoding output from `IWICBitmapScaler`, `IWICBitmapClipper`, or `IWICBitmapFlipRotator`.

## Verification

- **Win64 C++ apps (built with Zig `x86_64-windows-gnu`, stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w87_609/`):**
  - `m13_wic_transform_app.exe`: baseline failed `CreateBitmapClipper`/`CreateBitmapFlipRotator` (`0x80004001`, 3/11 passed); after the clipper/flip-rotator implementation it caught `frame->WriteSource` returning `0x80004002` (25/29 passed); after fixing `read_bitmap_source` it passed **30/30** (`exit_code=0`, `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`), covering quadrant clipping, all rotate/flip combinations, non-square `4x2 -> 2x4` rotation, and chained `Clipper -> FlipRotator -> PNG Encoder -> Decoder` roundtrip.
  - `m13_d2d_layer_stroke_app.exe`: passed **12/12** (`exit_code=0`, `hle_errors=0`, `unresolved=0`, `live_com_leaked=0`). Visual inspection of `m13_d2d_layer_stroke.png` confirmed solid, dashed, dotted, dash-dot, and custom offset strokes, a `0.5` opacity `ID2D1Layer` over a navy band, and a `0.8` opacity `ID2D1Layer` clipped by an `ID2D1EllipseGeometry` mask. No `d2d1_com.rs` changes were needed.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: 0 warnings, 0 errors.
  - `cargo test -p al-hle --lib wic_com`: 18/18 passed.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`, `cargo clippy -p al-hle --tests -j 2 -- -D warnings`, `cargo test -p al-hle --lib -q`, `cargo run -p xtask -- policy`, and `cargo run -p xtask -- devlog-check`: run and verified prior to commit.
