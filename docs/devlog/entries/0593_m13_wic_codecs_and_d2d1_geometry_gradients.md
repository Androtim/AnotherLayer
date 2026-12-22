# Entry 593: M13 WIC Image Codecs & Direct2D PathGeometry / Gradients / Transforms

## Goal

Exercise and verify two Milestone 13 desktop graphics paths with fresh Win64 C++ test programs built with Zig 0.15.2 under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w83`:

1. `windowscodecs.dll` (WIC): multi-format decoding (PNG, BMP, JPEG) from filename and stream, format conversion to `32bppBGRA`, image scaling via `CreateBitmapScaler`, pixel accuracy checks, and zero COM leaks.
2. `d2d1.dll` (Direct2D): `ID2D1PathGeometry` cubic Bezier curves, multi-stop linear and radial gradient brushes, CPU-backed `ID2D1Bitmap` rendering with rotation/scale transforms, and `PushAxisAlignedClip` / `PopAxisAlignedClip`.

## Root Cause Found & Fixed

### WIC `IWICImagingFactory::CreateBitmapScaler` was unimplemented (`E_NOTIMPL`)

On the baseline run of `m13_wic_codecs_app.exe`:

- PNG, BMP, and JPEG decoding (`CreateDecoderFromFilename`, `GetFrame(0)`, `GetSize`, `GetPixelFormat`), `CreateFormatConverter` to `32bppBGRA`, exact quadrant pixel checks, and `CreateStream` + `CreateDecoderFromStream` all passed.
- `CreateBitmapScaler` (vtable slot 11 on `IWICImagingFactory`) returned `0x80004001` (`E_NOTIMPL`) for all three formats (`39 passed, 3 failed`).

### Fix in `crates/al-hle/src/wic_com.rs`

- Added `IID_IWIC_BITMAP_SCALER` (`00000302-A8F2-4877-BA0A-FD2B6645FB94`) and `WicPayload::BitmapScaler`.
- Added `DecodedImage::scale(dst_width, dst_height, mode)`:
  - Nearest-neighbor sampling for `mode == 0` (`WICBitmapInterpolationModeNearestNeighbor`).
  - Overlap-weighted box-area averaging for downscaling in Fant mode (`mode == 3`).
  - Bilinear sampling for `Linear`, `Cubic`, `HighQualityCubic`, and Fant upscaling.
- Wired `wic_factory_create_bitmap_scaler`, `wic_scaler_initialize`, `scaler_vtable()` (9 slots), `wic_query_interface`, `image_and_dpi_of_source`, and `factory_vtable()` slot 11.
- Added the headless-safe unit test `wic_bitmap_scaler_com_fant_nearest_and_bilinear` (holding `lock_global_os_ext_for_test()`), covering `QueryInterface`, Fant downscaling, re-initialization returning `WINCODEC_ERR_WRONGSTATE`, and zero leaked COM objects.

## Direct2D Visual Verification

`m13_d2d_geometry_app.exe` passed all 12 checks on the first run (`live_com_leaked=0`, `hle_errors=0`) with no changes needed in `crates/al-hle/src/d2d1_com.rs`. Inspecting the captured `640x480` image (`w83/captures/d2d_geo_m13.png`) confirmed:

- Top-left: smooth cubic Bezier `ID2D1PathGeometry` filled with a 3-stop linear gradient and outlined with a crisp 4px dark stroke.
- Top-right: ellipse filled with a smooth 3-stop offset radial gradient and clean 3px border.
- Bottom-left: `64x64` BGRA checkerboard bitmap cleanly rotated and scaled via `SetTransform`.
- Bottom-right: oversized ellipse and clamped linear-gradient rectangle cleanly clipped to the `PushAxisAlignedClip` boundary.

## Verification

- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-593`):
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib -q`: `1053 passed; 0 failed; 1 ignored` (12.15s).
  - `m13_wic_codecs_app.exe`: `pass=63 fail=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0` (PNG, BMP, JPEG decode + format convert + Fant `16x16 -> 8x8` scale + stream decode).
  - `m13_d2d_geometry_app.exe`: `pass=12 fail=0`, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0`, PNG visually verified.
- Windows (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`):
  - `cargo run -p xtask -- policy`: PASS.
  - `cargo run -p xtask -- devlog-check`: PASS.
