# Entry 0760: M13 Harden DirectWrite, MFPlat COM, and H.264 Decoder + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry760-m13-harden-dwrite-mfplat-h264-fuzz`
**Milestone:** M13 (DirectWrite, Media Foundation COM, and H.264/AVC decoder security-boundary hardening)

## Summary

Audited and hardened `crates/al-hle/src/dwrite_com.rs`, `crates/al-hle/src/mfplat_com.rs`, and `crates/al-hle/src/mfplat_h264.rs` against malformed font tables, adversarial guest COM pointers and slice ranges, unbounded container/table allocations, integer overflow/underflow, and mid-stream H.264 resolution/POC/MV attacks. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) plus targeted regression tests in `crates/al-hle/tests/entry760_dwrite_mfplat_h264_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### DirectWrite & SFNT Parser (`crates/al-hle/src/dwrite_com.rs`)
- Fixed `i32` subtraction overflow and `i32::MIN.abs()` panics in `font_match_key` when guest calls pass extreme `weight` or `stretch` values (such as `0x8000_0000` or `u32::MAX`) by switching to `u32::abs_diff`.
- Added a live `FontTableContext` pointer registry (`live_font_table_contexts`) used by `IDWriteFontFace::TryGetFontTable` / `ReleaseFontTable` and `IDWriteFontFileStream::ReadFileFragment` / `ReleaseFileFragment` so double-releases and forged guest pointers cannot trigger `Box::from_raw` memory corruption.
- Capped `IDWriteFontFace::GetDesignGlyphMetrics` at `MAX_DWRITE_GLYPH_INDICES_BATCH` (`65_536`) and enforced full canonical slice-range validation on `glyph_indices` and `glyph_metrics`.
- Upgraded single-pointer checks to full `is_valid_slice_range` checks across `rasterize_glyph_run_to_bitmap` (`glyph_advances`, `glyph_offsets`), `dw_face_get_glyph_run_outline_impl` (plus `.is_finite()` guards and 10-slot vtable range validation), `dw_fallback_map_characters_impl` (4-slot vtable and UTF-16 slice), `dw_factory5_analyze_container_type_impl`, `dw_factory5_unpack_font_file_impl`, `dw_imffl_create_stream_impl`, `dw_ffb_add_mapping_impl`, and `dw_fs_get_matching_fonts_props_impl`.
- Added upper caps `DWRITE_MAX_IN_MEMORY_FONT_FILES` (`4_096`) and `DWRITE_MAX_FALLBACK_MAPPINGS` (`4_096`), checked `off.checked_add(len)` in `TryGetFontTable`, and sorted `CmapMapping::Format12` groups by `start_cp` so binary search remains deterministic on unsorted tables.

### Media Foundation COM & Containers (`crates/al-hle/src/mfplat_com.rs`)
- Added `is_valid_slice_range` and `is_valid_mut_slice_range` with canonical user-space upper-bound and `checked_mul`/`checked_add` span checks, and applied them to `read_wstr_bounded`, `MfAttrValue::from_prop_variant` (`VT_VECTOR_UI1`), `mf_attr_get_string_impl`, `mf_attr_get_blob_impl`, `mf_attr_set_blob_impl`, `append_buffer_bytes`, `mf_bs_read_impl`, `mf_bs_write_impl`, `mf_buf2d_contiguous_copy_to_impl`, and `mf_buf2d_contiguous_copy_from_impl`.
- Hardened `com_vtable_slot` to validate both the vtable slice range up to `index + 1` and that the loaded function pointer itself is a valid guest pointer before indirect dispatch, and required canonical addresses in `mf_prop_variant_clear`.
- Fixed a `u128` to `usize` truncation wraparound in `MfSourceReaderState::seek_to_100ns` for WAV streams when seeking to `i64::MAX` at high sample rates by clamping to `wav.total_frames` in `u128` before casting.
- Capped `IMFDXGIBuffer::SetUnknown` at `MF_MAX_ATTRIBUTES_PER_STORE` and dropped replaced `ComUnknownRef` values outside the mutex lock.

### H.264 / AVC Decoder (`crates/al-hle/src/mfplat_h264.rs`)
- Fixed `usize` subtraction underflow panics in `predict_intra_16x16` and `predict_intra_chroma_8x8` (discovered directly by the new fuzzer) when an adversarial slice selects vertical, horizontal, or plane prediction on top-row (`py == 0`) or left-column (`px == 0`) macroblocks without available neighbors, falling back safely to `dc_def`.
- Fixed a mid-frame multi-slice SPS mismatch out-of-bounds panic in `H264Decoder::decode_slice` by verifying that continuation slices match the active frame's `(mb_w, mb_h, bit_depth_y, bit_depth_c)`.
- Fixed out-of-bounds panics on DPB resolution mismatches and empty reference lists in `is_col_zero`, `derive_temporal_direct_block`, and `apply_direct_region`, plus defensive `.get(...)` checks in `decode_p_mb_pred` and `decode_cabac_p_mb_pred`.
- Replaced overflowing `i32` subtractions and `.abs()` calls with `i64` clamping and `abs_diff`/`unsigned_abs` across deblocking boundary-strength MV diffs, `implicit_bipred_weights`, `is_col_zero`, and `derive_temporal_direct_block`.
- Clamped VUI `max_num_reorder_frames` to `MAX_DPB_FRAMES` in `finish_active_frame` and used `checked_add` for CAVLC `level_code`.

## New Tests
- `crates/al-hle/tests/entry760_dwrite_mfplat_h264_fuzz_hardening.rs`:
  - `entry760_dwrite_com_1000_case_sfnt_com_fuzz_hardening`: targeted regressions (unsorted Format 12 cmap, extreme `weight`/`stretch` `GetFirstMatchingFont`, `GetDesignGlyphMetrics` cap and edge pointers, `ReleaseFontTable` double-release and forged pointer safety, `CreateGlyphRunAnalysis`/`Factory5`/`FontFallbackBuilder` slice bounds) + 1,000 deterministic `SplitMix64` SFNT/TTC/UTF-16/COM fuzz cases.
  - `entry760_mfplat_com_1000_case_attrs_buffers_reader_fuzz_hardening`: targeted regressions (`IMFAttributes`/`IMFByteStream`/`IMF2DBuffer` canonical slice bounds, forged null-slot COM vtable rejection, `mf_prop_variant_clear` non-canonical pointer safety, `IMFDXGIBuffer::SetUnknown` cap, `WAV` `i64::MAX` seek clamping) + 1,000 deterministic `SplitMix64` container and COM fuzz cases.
  - `entry760_mfplat_h264_1000_case_nal_sps_pps_slice_fuzz_hardening`: targeted regressions (mid-frame SPS resolution mismatch rejection, DPB 16x16-to-32x32 B-slice Direct spatial/temporal bounds, `Intra_16x16` and chroma `(0,0)` neighbor-underflow guard, Exp-Golomb/AVCC/RBSP error paths) + 1,000 deterministic `SplitMix64` Annex-B/AVCC/SPS/PPS/slice/MP4-box fuzz cases.

## Files Changed
- `crates/al-hle/src/dwrite_com.rs`
- `crates/al-hle/src/mfplat_com.rs`
- `crates/al-hle/src/mfplat_h264.rs`
- `crates/al-hle/tests/entry760_dwrite_mfplat_h264_fuzz_hardening.rs`
- `docs/devlog/entries/0760_m13_harden_dwrite_mfplat_h264_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry760_dwrite_mfplat_h264_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry760_dwrite_mfplat_h264_fuzz_hardening -j 2 -- --nocapture`: PASS (3 passed, 0 failed in 0.10s).
  - `cargo test -p al-hle -j 2 --lib dwrite_com`: PASS (30 passed, 0 failed in 0.48s).
  - `cargo test -p al-hle -j 2 --lib mfplat_com`: PASS (53 passed, 0 failed, 1 ignored in 1.02s).
  - `cargo test -p al-hle -j 2 --lib mfplat_h264`: PASS (38 passed, 0 failed in 0.10s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry760_dwrite_mfplat_h264_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry760_dwrite_mfplat_h264_fuzz_hardening -j 2 -- --nocapture`: PASS (3 passed, 0 failed in 0.05s).
  - `cargo test -p al-hle -j 2 --lib dwrite_com`: PASS (30 passed, 0 failed in 0.13s).
  - `cargo test -p al-hle -j 2 --lib mfplat_com`: PASS (53 passed, 0 failed, 1 ignored in 1.08s).
  - `cargo test -p al-hle -j 2 --lib mfplat_h264`: PASS (38 passed, 0 failed in 0.13s).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-760`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-760`: PASS.
