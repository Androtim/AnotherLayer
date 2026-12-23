# Entry 0738: M13 Harden WIC Image Decoders, Direct2D COM Layer, and Win32 GDI/ICO/BMP Parsers + 2x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry738-m13-harden-wic-d2d1-image-decoders-fuzz`
**Milestone:** M13 (WIC image decoder, bitmap/icon parser, and Direct2D COM hardening)

## Summary

Audited our untrusted-input image decoders and graphics COM layers in `crates/al-hle/src/` (`wic_com.rs`, `wic_encode.rs`, `wic_gif.rs`, `wic_ico_tiff.rs`, `wic_jpeg.rs`, and `d2d1_com.rs`). Fixed out-of-bounds buffer reads on truncated images, unbounded memory allocations on progressive JPEG coefficient grids, oversized TIFF array tags, huge GIF/TIFF decompression pre-allocations, unbounded `CreateGeometryGroup` and `DrawText` lengths, refcount wrap risks, unbounded file reads in WIC file/stream loaders, and non-finite float propagation in Direct2D path/dash math. Added targeted regression tests and two deterministic 1,000-case `SplitMix64` fuzz harnesses (2,000+ total cases) in `crates/al-hle/tests/entry738_wic_d2d1_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### WIC Decoders, Encoders, and COM Layer (`crates/al-hle/src/wic_*.rs`)
- `crates/al-hle/src/wic_com.rs`:
  - Validated source pixel buffer lengths with checked arithmetic in `copy_packed_rows`, `DecodedImage::{convert, scale, flip_rotate}`, and `ExtImage::{scale, flip_rotate}` so truncated or zero-dimension buffers return `WINCODEC_ERR_BADIMAGE` / `WINCODEC_ERR_BADHEADER` instead of panicking.
  - Replaced unbounded `std::fs::read` calls in `wic_factory_create_decoder_from_filename`, `wic_factory_create_decoder_from_file_handle`, and `wic_stream_init_from_filename` with a bounded `read_file_bounded` helper using `File::take(WIC_MAX_INPUT_BYTES + 1)`.
  - Switched `wic_add_ref` and `wic_query_interface` refcount increments to a saturating CAS helper (`saturating_inc_ref`), clamped `ul_offset` before `usize` cast in `wic_stream_init_from_istream_region`, and used `checked_add` for Huffman symbol counts in `HuffmanTable::build`.
- `crates/al-hle/src/wic_encode.rs`:
  - Validated source pixel buffer length in `encode_bmp` and `encode_png` and switched stride/raw-length math to checked arithmetic.
- `crates/al-hle/src/wic_gif.rs`:
  - Added an entry-level `WIC_MAX_INPUT_BYTES` guard, capped initial LZW `Vec::with_capacity` to prevent 64 MiB pre-allocation spikes on tiny truncated GIFs, checked buffer bounds in `deinterlace_rows`, and switched cursor/bit-position bounds checks to overflow-safe math.
- `crates/al-hle/src/wic_ico_tiff.rs`:
  - Added `WIC_MAX_INPUT_BYTES` entry guards to `decode_ico` and `decode_tiff_with_dpi`.
  - Bounded `TiffReader::read_entry_ints` with per-tag element caps (up to `TIFF_MAX_TAG_VALUES = 65_536` for strip/tile arrays, `768` for color maps, `16` for scalar/channel tags) so a malicious tag count cannot force tens of megabytes of allocation.
  - Capped initial `Vec::with_capacity` in `decompress_packbits` and `decompress_tiff_lzw`, checked offset additions in `read_le_*` / `TiffReader::read_*`, and ensured scaled DPI values stay finite.
- `crates/al-hle/src/wic_jpeg.rs`:
  - Added a `WIC_MAX_INPUT_BYTES` entry guard, capped cumulative progressive `SOF2` coefficient grid memory against `WIC_MAX_DECODED_BYTES` (stopping 30-byte headers from allocating >1 GiB), and capped progressive `SOS` scans at `JPEG_MAX_PROGRESSIVE_SCANS = 256`.
  - Removed `unwrap()` calls in `decode_progressive_scan`, guarded block indexing with `.get_mut(...)`, and used `wrapping_add` in AC successive-approximation refinement to prevent signed overflow panics.

### Direct2D COM Layer (`crates/al-hle/src/d2d1_com.rs`)
- Capped `fac_create_geo_group_impl` geometry array counts at `D2D1_MAX_GEOMETRY_FIGURES` (4,096) before allocating `Vec::with_capacity`, preventing OOM panics on giant `count` values.
- Capped `rt_draw_text_impl` UTF-16 slice length at `D2D1_MAX_TEXT_LEN` (65,536).
- Switched `unk_qi_impl` / `unk_add_ref_impl` to saturating refcount increments and cleared `magic = 0` before freeing in `unk_release_impl`.
- Guarded `flatten_cubic`, `flatten_quadratic`, and `flatten_arc` against non-finite coordinates and path point cap overflow, and guarded `resolve_dash_pattern` / `build_dash_geometry` against non-finite `dash_offset * sw` and `stroke_width`.

## New Tests
- `crates/al-hle/tests/entry738_wic_d2d1_fuzz_hardening.rs`:
  - `entry738_targeted_regression_edge_cases`: verifies truncated/zero-dim `DecodedImage` operations, progressive JPEG >1 GiB coefficient grid bomb rejection, TIFF 10M-element tag bomb rejection, truncated GIF LZW pre-alloc safety, Direct2D `CreateGeometryGroup` `count = 1_000_000_000` rejection, `PathGeometry` `NaN`/`Inf`/extreme-arc handling, extreme `StrokeStyle` dash offsets, and null/corrupt-magic COM pointers.
  - `entry738_wic_image_decoders_1000_fuzz_cases`: 1,000 deterministic `SplitMix64` structured and mutated cases across PNG, BMP (including `BI_BITFIELDS` and top-down), JPEG, GIF, ICO, TIFF, WebP, and TGA decode, format conversion, scaling, clipping, flip/rotate, `CopyPixels`, and WIC COM stream/decoder/converter pipelines.
  - `entry738_d2d1_com_layer_1000_fuzz_cases`: 1,000 deterministic `SplitMix64` cases across Direct2D factory, HWND render target, bitmaps, brushes, gradient stops, stroke styles, path/group/transformed geometries, layers, clips, transforms, draw calls, and hostile/null COM pointers.

## Files Changed
- `crates/al-hle/src/wic_com.rs`
- `crates/al-hle/src/wic_encode.rs`
- `crates/al-hle/src/wic_gif.rs`
- `crates/al-hle/src/wic_ico_tiff.rs`
- `crates/al-hle/src/wic_jpeg.rs`
- `crates/al-hle/src/d2d1_com.rs`
- `crates/al-hle/tests/entry738_wic_d2d1_fuzz_hardening.rs`
- `docs/devlog/entries/0738_m13_harden_wic_d2d1_image_decoders_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry738_wic_d2d1_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.83s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry738_wic_d2d1_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.69s).
  - `cargo test -p al-hle -j 2 --lib wic_com`: PASS (22 passed, 0 failed in 0.06s).
  - `cargo test -p al-hle -j 2 --lib d2d1_com`: PASS (21 passed, 0 failed in 0.17s).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-738`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-738`: PASS.
