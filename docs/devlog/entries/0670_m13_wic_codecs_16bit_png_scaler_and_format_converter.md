# Entry #670: M13 WIC Codecs, 16-bit PNG, Scaler, and Format Converter Hardening

## Summary

Audited and hardened `crates/al-hle/src/wic_com.rs` (zero external crates, strict single-file scope) across high-bit-depth pixel formats, `IWICFormatConverter`, `IWICBitmapScaler`, 16-bit PNG decoding, and BMP/PNG/zlib edge cases:

1. **High-bit-depth and common pixel formats (`IWICFormatConverter`, `IWICBitmap`, `IWICBitmapLock`, `WICConvertBitmapSource`):**
   - Added official `wincodec.h` GUID constants: `GUID_WIC_PIXEL_FORMAT_48BPP_RGB` (`6FDDC324-4E03-4BFE-B185-3D77768DC915`), `GUID_WIC_PIXEL_FORMAT_64BPP_RGBA` (`6FDDC324-4E03-4BFE-B185-3D77768DC916`), and `GUID_WIC_PIXEL_FORMAT_128BPP_RGBA_FLOAT` (`6FDDC324-4E03-4BFE-B185-3D77768DC919`), plus `WIC_BITMAP_INTERPOLATION_MODE_*` constants (`0..=4`).
   - Added an internal `WicExtPixelFormat` / `ExtImage` / `WicBuffer` layer inside `wic_com.rs` so `pub enum WicPixelFormat` and `pub struct DecodedImage` stay unchanged for `wic_encode.rs` and the other codec modules while COM objects support all 9 formats (`8bppGray`, `24bppRGB`, `24bppBGR`, `32bppRGBA`, `32bppBGRA`, `32bppPBGRA`, `48bppRGB`, `64bppRGBA`, `128bppRGBAFloat`) end-to-end across all 81 conversion pairs.
   - Shared exact `premul_u8` / `unpremul_u8` helpers (round-half-up `(c * a + 127) / 255` and `((c * 255 + a / 2) / a).min(255)` with `a == 0` -> `0`), exact 8-bit <-> 16-bit (`* 257` / `(c + 128) / 257`), and NaN/infinity-safe float clamping.
   - Updated `IWICBitmapFrameEncode::WriteSource` to clip and convert `HighDepth` sources cleanly to 8-bit for BMP/PNG encoding.

2. **16-bit PNG decoding (`decode_png_ext`):**
   - Added support for 16-bit PNG (`bit_depth == 16`, color types `0`, `2`, `4`, `6`), converting big-endian 16-bit PNG samples to little-endian `48bppRGB` (color types `0`, `2`) and `64bppRGBA` (color types `4`, `6`) with exact PNG filter byte stride (`raw_bpp`).
   - COM decoders preserve full 16-bit precision; `decode_png` downsamples cleanly to 8-bit `Rgb24`/`Rgba32`.
   - Rejected invalid `color_type == 3 && bit_depth == 16`, duplicate `PLTE`, and `PLTE` after `IDAT` with `WINCODEC_ERR_BADHEADER`.

3. **`IWICBitmapScaler` and codec hardening:**
   - Added full `f64`-precision scaling on `ExtImage` (`48bppRGB`, `64bppRGBA`, `128bppRGBAFloat`) for `NearestNeighbor`, `Linear`, and `Fant` box-area downscaling (preserving HDR values > 1.0 and 16-bit midpoints).
   - Hardened `decode_bmp` to use checked `file_stride` arithmetic and enforce `bfOffBits >= 66` for 32-bit `BI_BITFIELDS` so pixel data cannot overlap color masks.
   - Hardened `inflate_zlib_bounded` with checked offset math and bounded initial `Vec::with_capacity` so a small truncated/corrupt IDAT stream claiming large dimensions cannot pre-allocate 64 MiB upfront.

4. **Deterministic unit tests and 1,000-case fuzz suite:**
   - `entry670_format_converter_high_bit_depth_and_premul_roundtrip`: checks all 81 `CanConvert` pairs, unknown GUID rejection, exact 8-bit <-> 16-bit round-trip for all 256 values, premul/unpremul round-trip and `c > a` clamping, float NaN/inf clamping, `IWICBitmapLock` on `64bppRGBA`, and end-to-end 16-bit PNG COM decoding across color types `0`, `2`, `4`, `6`.
   - `entry670_bitmap_scaler_modes_edge_clamping_and_midpoints`: checks `NearestNeighbor`, `Linear` (exact 2x2 -> 3x3 edge clamping and 0.5 midpoint), `Fant` (4x4 -> 2x2, 3x3 -> 2x2 fractional, mixed 3x3 -> 2x4, and 2x2 -> 1x1), 1x1 upscale, HDR float/16-bit precision preservation, and invalid arg rejection.
   - `entry670_bmp_png_edge_cases_and_1000_case_fuzz`: checks bottom-up vs top-down BMP, 24-bit row padding across widths `1, 2, 3, 4, 5, 7`, `BI_BITFIELDS` masks and overlap rejection, `biHeight == i32::MIN`, odd-width BMP/PNG encode round-trips, duplicate/late `PLTE`, every truncation offset on valid PNG/BMP buffers, and a 1,000-case deterministic malformed-image fuzz test (including a 4096x4096 bomb PNG with 4-byte IDAT) with zero panics and only negative HRESULT errors.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo fmt -p al-hle -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-hle --lib wic -q`: 37 passed, 0 failed (0.01s).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-hle --lib -q`: 1101 passed, 1 ignored, 1 unrelated flaky timing test (`async_io::tests::cancel_io_ex_aborts_queued_overlapped_read_cleanly`, which passed 1/1 in 0.27s on re-run).
  - `cargo test -p al-hle --lib wic -q`: 37 passed, 0 failed (0.07s).
  - `xtask policy`: PASS (1280 files scanned).
  - `xtask devlog-check`: PASS (48 progress/trace files validated).
