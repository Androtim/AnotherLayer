# Entry #395: Pure-Rust PE64 Loader & Resource Decoder Hardening (Manifest, Bitmap, Accelerator, Delay-Load, TLS, and 4,500-Case Fuzz Suite)

- Date: 2026-12-20
- Branch: `entry395-loader-pe64-manifest-bitmap-accel-delayload-fuzz` (base `b7cb892`)
- Scope: `crates/al-loader/**` and `docs/devlog/entries/0395_loader_pe64_manifest_bitmap_accel_delayload_fuzz.md` only (0 external crates, `#![forbid(unsafe_code)]`, strictly CPU-only)

## Summary

Added panic-free, bounds-checked, pure-Rust decoders for `RT_MANIFEST` (UTF-8 and UTF-16LE), `RT_BITMAP` (DIB to RGBA8), `RT_ACCELERATOR` (`ACCELTABLEENTRY`), and `DecodedTlsDirectory` callback extraction in `crates/al-loader`, tightened section-boundary checks in `delay_import.rs`, re-exported all new APIs from `lib.rs`, and added a 4,500-case deterministic adversarial fuzz suite.

## Changes

1. **`RT_MANIFEST` (type 24) XML decoder (`crates/al-loader/src/resource_decoders.rs`)**
   - Added `RequestedExecutionLevel`, `DecodedManifest`, `decode_manifest_text`, `decode_manifest`, `decode_manifest_xml`, `extract_decoded_manifest`, `extract_decoded_manifest_in_pe`, and `MAX_MANIFEST_SUPPORTED_OS` (64).
   - Supports UTF-8 (with or without BOM) and UTF-16LE (with or without BOM, including BOM-less heuristic detection) while rejecting empty payloads, odd-length UTF-16LE, interior NUL bytes, oversized inputs, unclosed tags/comments/CDATA, and excessive nesting depth or tag counts.
   - Uses an iterative, quote-aware, namespace-prefix-tolerant scanner to extract `dpi_aware`, `dpi_awareness` (reusing `DpiAwareness` with `<dpiAwareness>` precedence over `<dpiAware>`), `common_controls_v6` (scoped inside `<dependency>`/`<dependentAssembly>`), `requested_execution_level` (`asInvoker`, `highestAvailable`, `requireAdministrator`), `long_path_aware`, `active_code_page`, and deduplicated `supported_os_guids`.

2. **`RT_BITMAP` (type 2) DIB decoder (`crates/al-loader/src/resource_decoders.rs`)**
   - Added `DecodedBitmap`, `decode_bitmap`, `BITMAPV4HEADER_SIZE` (108), `BITMAPV5HEADER_SIZE` (124), `BI_RGB` (0), `BI_BITFIELDS` (3), `MAX_BITMAP_WIDTH` (16,384), `MAX_BITMAP_HEIGHT` (16,384), and `MAX_BITMAP_PIXELS` (16,777,216 = 64 MiB RGBA8 max).
   - Decodes 40-byte `BITMAPINFOHEADER`, 108-byte `BITMAPV4HEADER`, and 124-byte `BITMAPV5HEADER` for 1/4/8/24/32-bpp bottom-up and top-down `BI_RGB` and 32-bpp `BI_BITFIELDS` DIBs into validated top-down RGBA8 buffers.
   - Rejects `i32::MIN` heights, non-positive widths, invalid plane counts or bit depths, oversized dimensions/pixel counts, overlapping or non-contiguous bitfield masks, out-of-range `biClrUsed` values, out-of-bounds palette indices, and truncated buffers using checked arithmetic throughout.

3. **`RT_ACCELERATOR` (type 9) decoder (`crates/al-loader/src/resource_decoders.rs`)**
   - Added `DecodedAccelerator`, `decode_accelerator_table`, `ACCELTABLEENTRY_SIZE` (8), `FVIRTKEY`, `FNOINVERT`, `FSHIFT`, `FCONTROL`, `FALT`, `FEND`, and `MAX_ACCELERATOR_ENTRIES` (4,096).
   - Stops cleanly at `FEND` and rejects empty, unaligned, unterminated, or oversized tables.

4. **Delay-Load Import hardening (`crates/al-loader/src/delay_import.rs`)**
   - Explicitly rejects `name_rva == 0` after legacy VA subtraction (`grAttrs & 1 == 0`).
   - Replaced raw `rva_to_offset` lookups for DLL names and Hint/Name entries with section-bounded `rva_raw_remaining` slices via `read_section_c_string`, preventing strings from reading across section boundaries into adjacent raw file bytes.
   - Verified both `delay_import` and `delay_imports` (raw and mapped) handle modern RVA and legacy VA descriptors cleanly.

5. **TLS Directory callback extractor (`crates/al-loader/src/tls.rs`)**
   - Added `DecodedTlsDirectory`, `parse_tls_directory`, and `parse_tls_directory_from_mapped` returning raw data range/size, `index_rva`, `size_of_zero_fill`, `characteristics`, `alignment_bytes`, and bounded `callback_vas`/`callback_rvas` without copying raw template data on disk.

6. **Crate re-exports (`crates/al-loader/src/lib.rs`)**
   - Re-exported the new `RT_MANIFEST`, `RT_BITMAP`, `RT_ACCELERATOR`, and TLS directory types, constants, and functions from the crate root.

## Verification

- Added `crates/al-loader/tests/entry395_pe64_manifest_bitmap_accel_delayload_fuzz.rs` with 8 tests (7 targeted unit/round-trip/rejection tests plus `fuzz_4500_adversarial_manifest_bitmap_accel_delayload_tls` covering 900 manifest, 1,000 bitmap, 700 accelerator, 1,000 delay-load, and 900 TLS adversarial cases with 0 panics).
- `cargo fmt --check`: passed.
- `cargo clippy -p al-loader --tests -- -D warnings`: passed (0 warnings).
- `cargo test -p al-loader`: 94 passed, 0 failed, 0 ignored across 8 test binaries (`al-loader` unit 62, `entry335` 4, `entry344` 5, `entry377` 3, `entry395` 8, `loader_fuzz_hardening` 2, `pe64_fuzz_hardening` 5, `pe64_spec_abi_and_fuzz` 5; `entry395` completed in 0.02s).
