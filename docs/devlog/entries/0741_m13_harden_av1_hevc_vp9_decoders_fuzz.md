# Entry 0741: M13 Harden AV1, HEVC/H.265, and VP9 Video Bitstream Decoders + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry741-m13-harden-av1-hevc-vp9-decoders-fuzz`
**Milestone:** M13 (AV1, HEVC/H.265, and VP9 video bitstream decoder hardening)

## Summary

Audited and hardened the three modern video bitstream decoders in `crates/al-hle/src/`: `mfplat_av1.rs`, `mfplat_hevc.rs`, and `mfplat_vp9.rs`. Fixed integer overflow and underflow hazards in Exp-Golomb/RPS/weight/QP/MV math, silent ID truncation, missing frame-dimension and tile/entry-point caps, cross-slice SPS mismatches, mid-frame sequence-header swaps, failed-frame segmentation buffer mismatches, and oversized allocations on tiny truncated headers. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) in `crates/al-hle/tests/entry741_av1_hevc_vp9_fuzz_hardening.rs` using zero external crates.

## Key Hardening Fixes

### AV1 Decoder (`crates/al-hle/src/mfplat_av1.rs`)
- Added `MAX_OBUS_PER_TU` (65,536) in `parse_obus` and `MAX_PENDING_TILE_BYTES` (64 MiB) in `Av1Decoder::decode_temporal_unit`, and switched 64-bit MP4 box size conversion in `parse_mp4_av1_frames` to `usize::try_from`.
- Validated `frame_width`, `upscaled_width`, and `frame_height` against `1..=MAX_AV1_WIDTH/HEIGHT`, bounded `tile_cols`/`tile_rows` to `1..=MAX_TILE_COLS/ROWS`, and verified `context_update_tile_id < tile_cols * tile_rows`.
- Cleared pending frame header and tile buffers when a new `OBU_SEQUENCE_HEADER` arrives mid-stream, removed `unwrap()` calls on `pending_hdr`, validated `tg_start <= tg_end < num_tiles` and byte offsets in `parse_tile_group_header`, rejected empty tile payloads before `FrameState::new`, checked `saved_segment_ids` length before `copy_from_slice`, and checked `tile_size_bytes` bounds and addition overflow in `decode_frame_tiles`.

### HEVC/H.265 Decoder (`crates/al-hle/src/mfplat_hevc.rs`)
- Guarded `HevcBitReader::read_se` against `u32::MAX` negation overflow, validated scaling list `dc_minus8` (`-7..=247`) and `delta` (`-128..=127`) with `rem_euclid(256)`, and hardened `parse_short_term_rps` with checked delta-POC arithmetic and spec-compliant caps (`<= 16` pics, `<= 32767` delta).
- Fixed silent `u8` truncation on `sps_id` and `pps_id` checks, bounded `log2_max_poc_lsb` (`4..=16`), `max_dec_pic_buffering_minus1` (`<= 15`), CB/TB log2 ranges, and required `pic_width`/`pic_height` to be multiples of `1 << log2_min_cb_size` with valid conformance crop windows (preventing zero-width/zero-height 4:2:0 chroma buffers and `cropped_dimensions` overflow).
- Bounded PPS `init_qp_minus26` (`-38..=25`), tile grid dimensions (`<= 255` cols/rows, `<= 256` widths/heights), `log2_parallel_merge_level` (`<= 6`), and slice `num_entry_points` (`<= 4096`), `offset_len_minus1` (`<= 31`), `slice_segment_address < pic_size_in_ctbs`, and checked extension bit counts.
- Used `i64`/saturating math in `parse_pred_weight_list`, `parse_pred_weight_table`, `scale_mv`, `slice_qp_y`, `HevcPicture::new` tile boundaries, and wrapping math in `derive_poc`.
- Rejected empty slice payloads (`data_byte_offset >= rbsp.len()`) before allocating `HevcPicture`, and verified that non-first slice segments match the active picture's dimensions, CTB size, and bit depth.

### VP9 Decoder (`crates/al-hle/src/mfplat_vp9.rs`)
- Added `MAX_FRAME_PIXELS` (`4096 * 4096`) and non-zero dimension checks in `read_frame_size`, rejected empty tile payloads before `alloc_frame_buffers()`, and used overflow-safe offset checks in `decode_frame`, `decode_tiles`, and `BoolDecoder::new`.
- Fixed a slice-length mismatch panic in `prev_segment_ids.copy_from_slice(&self.segment_ids)` when a failed mid-stream dimension change preceded a frame at the previous resolution, by resizing segment buffers in `compute_image_size` whenever lengths differ.
- Hardened `predict_inter` with `i64` scaling/coordinate math, VP9 reference scaling ratio checks (`[1/16, 2]`), `block_interp_filter` and `ref_frame` bounds checks, reference plane length checks, bounded intermediate buffer height (`8..=2048`), and saturating MV arithmetic.

## New Tests
- `crates/al-hle/tests/entry741_av1_hevc_vp9_fuzz_hardening.rs`:
  - `entry741_av1_1000_case_obu_fuzz_hardening`: 1,000 deterministic `SplitMix64` AV1 OBU cases (plus targeted adversarial OBUs, overlong LEB128, mid-frame sequence header swaps, giant-dimension zero-tile bombs, and mutated `av1C` configs) exercised via `CLSID_AL_AV1_DECODER_MFT`.
  - `entry741_hevc_1000_case_annexb_hvcc_fuzz_hardening`: 1,000 deterministic `SplitMix64` HEVC Annex-B (`MF_VIDEO_FORMAT_HEVC`) and MP4 `hvc1`/`hvcC` (`MF_VIDEO_FORMAT_HVC1`) NAL cases (plus targeted hostile VPS/SPS/PPS/SliceHeader RBSPs and emulation-prevention payloads) exercised via `CLSID_AL_HEVC_DECODER_MFT`.
  - `entry741_vp9_1000_case_ivf_frame_fuzz_hardening`: 1,000 deterministic `SplitMix64` VP9 raw frame, IVF-extracted packet, Annex-B superframe, and `vpcC` cases (plus valid-decode sanity check, failed-resize segmentation regression test, and hostile Profile 0/2 headers) exercised via `CLSID_AL_VP9_DECODER_MFT`.

## Files Changed
- `crates/al-hle/src/mfplat_av1.rs`
- `crates/al-hle/src/mfplat_hevc.rs`
- `crates/al-hle/src/mfplat_vp9.rs`
- `crates/al-hle/tests/entry741_av1_hevc_vp9_fuzz_hardening.rs`
- `docs/devlog/entries/0741_m13_harden_av1_hevc_vp9_decoders_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry741_av1_hevc_vp9_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.64s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry741_av1_hevc_vp9_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.88s).
  - `cargo test -p al-hle -j 2 --lib mfplat_av1`: PASS (6 passed, 0 failed in 1.86s).
  - `cargo test -p al-hle -j 2 --lib mfplat_hevc`: PASS (9 passed, 0 failed in 0.14s).
  - `cargo test -p al-hle -j 2 --lib mfplat_vp9`: PASS (4 passed, 0 failed in 0.55s).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-741`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-741`: PASS.
