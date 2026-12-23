# Entry 0746: M13 Harden Opus/CELT, Ogg/FLAC, and WebP/VP8 Decoders + 3x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-23
**Branch:** `entry746-m13-harden-opus-flac-webp-decoders-fuzz`
**Milestone:** M13 (Opus/CELT, Ogg/FLAC, and WebP/VP8/VP8L decoder hardening)

## Summary

Audited and hardened the remaining untrusted-bitstream audio and image decoders in `crates/al-hle/src/`: `mfplat_opus.rs`, `mfplat_opus_celt.rs`, `mfplat_ogg_flac.rs`, `wic_webp.rs`, and `wic_webp_vp8.rs`. Fixed an Opus code-3 VBR + padding slice-underflow panic, `EcDec` zero-range infinite-loop and divide-by-zero/shift-overflow hazards, a CELT `deinterleave_hadamard` out-of-bounds panic on non-power-of-2 band strides, FLAC Mid-Side stereo `i64` overflow panics, negative seek-position bugs in `ParsedFlac::seek_frame` and `OggStreamInfo::seek_cursor`, a 320 MiB VP8L meta-prefix Huffman group memory-amplification bomb, and truncated VP8 keyframe over-read allocations. Added three deterministic 1,000-case `SplitMix64` fuzz harnesses (3,000 total structured and mutated cases) in `crates/al-hle/tests/entry746_opus_flac_webp_fuzz_hardening.rs` with zero external crates.

## Key Hardening Fixes

### Opus & CELT (`crates/al-hle/src/mfplat_opus.rs`, `crates/al-hle/src/mfplat_opus_celt.rs`)
- Fixed `parse_packet_frames` code-3 VBR + padding parsing by passing `&packet[..end]` to `parse_frame_len` (preventing `pos` from advancing past `end` and panicking on `end - pos`), added checked arithmetic and early abort in the `0xFF` padding loop, and checked frame-length summation.
- Hardened `EcDec`: guarded `normalize` against `self.rng == 0` infinite loops, guarded `decode`/`decode_bin`/`dec_bit_logp`/`dec_icdf` against divide-by-zero, empty tables, and shift overflows, clamped `dec_update` and `dec_laplace` frequency ranges, and used saturating `nbits_total` accounting.
- Hardened `parse_opus_tags` with checked `vendor_len + 4` addition and a 1 MiB total tag-byte cap; fixed `prev + 1` overflow in `OpusDecoderState::decode_next_packet_with_discard` and out-of-bounds sample slicing in `decode_demuxed_opus_sample_with_discard`; sanitized non-finite PCM samples.
- Fixed a CELT `deinterleave_hadamard` out-of-bounds panic when `tf_change < 0` produced a non-power-of-2 `eff_b` (such as 12) by restricting `ORDERY_TABLE` Hadamard permutation strictly to power-of-2 strides in `2..=16` with bounds checks.
- Hardened `CeltDecoder::decode_frame` and helpers (`bits2pulses`, `pulses2bits`, `cache_max_bits`, `compute_qn`, `ncwrs_urow`, `decode_pulses`, `renormalise_vector`, `exp_rotation`, `haar1`, `anti_collapse`, `apply_tf_transform`, `apply_postfilter_and_deemph`) against invalid frame sizes, out-of-range band indices, short output slices, `i8::MIN` negation, zero strides, and `NaN` propagation.

### Ogg & FLAC (`crates/al-hle/src/mfplat_ogg_flac.rs`)
- Fixed Mid-Side stereo decorrelation (`channel_assign == 10`) in `decode_flac_frame` to compute `(mid + side) >> 1` and `(mid - side) >> 1` in `i128` with clamping, preventing `i64` overflow panics on extreme 32-bit/wasted-bit samples.
- Validated `FlacStreamInfo` (`sample_rate != 0`, `channels` in `1..=8`, `bits_per_sample` in `4..=32`) and used checked offset arithmetic in `decode_flac_frame`, plus a zero-advance guard in `parse_flac`.
- Fixed negative seek positions (`pos_100ns < 0`) in `ParsedFlac::seek_frame` and `OggStreamInfo::seek_cursor` so they return `0` instead of wrapping to `u64::MAX` and returning end-of-stream.
- Hardened `ParsedFlac::encode_frame_bytes` against out-of-bounds `frame_idx` and invalid `bits_per_sample` shift counts, and capped total assembled Ogg packets at `MAX_OGG_PACKETS = 500_000` in `parse_ogg`.

### WebP RIFF / ALPH / VP8L / VP8 (`crates/al-hle/src/wic_webp.rs`, `crates/al-hle/src/wic_webp_vp8.rs`)
- Fixed a VP8L meta-prefix Huffman group OOM bomb in `decode_vp8l_image_data` by reducing `MAX_HUFFMAN_GROUPS` from `65_536` (320 MiB) to `4_096` (20 MiB max), checking `br.remaining_bits() >= num_htree_groups * 20` before allocation, and capping initial `Vec::with_capacity` to 64.
- Added buffer and transform-image dimension validation to `apply_predictor_inverse`, `apply_color_inverse`, and `apply_color_indexing_inverse`, guarded `prefix_decode` against codes `>= 40`, and switched RIFF/ANMF offset checks to `checked_add`.
- Added `overread_bytes` tracking to VP8 `BoolDecoder`, rejected `first_part_size == 0`, rejected truncated VP8 frame headers (`hdr.is_overread(4)`) before allocating Y/U/V macroblock planes, aborted truncated macroblock rows cleanly (`is_overread(8)`), and checked all plane dimension multiplications.

## New Tests
- `crates/al-hle/tests/entry746_opus_flac_webp_fuzz_hardening.rs`:
  - `entry746_opus_celt_1000_case_fuzz_hardening`: targeted regressions + 1,000 deterministic `SplitMix64` Opus/CELT packets (all 32 TOC configs, codes 0/1/2/3, transient CELT, mutated `OpusHead`) driven through the Media Foundation Opus MFT (`IMFTransform`).
  - `entry746_ogg_flac_1000_case_fuzz_hardening`: targeted regressions + 1,000 deterministic `SplitMix64` CRC-repaired native FLAC, Ogg-FLAC, Ogg-Opus, Ogg-Vorbis, Ogg-Theora, and raw mutated streams.
  - `entry746_webp_vp8_vp8l_1000_case_fuzz_hardening`: targeted regressions (VP8L 65,536-group OOM bomb, truncated 4096x4096 VP8 keyframe, >64 ANMF frames) + 1,000 deterministic `SplitMix64` VP8L, VP8, VP8X+ALPH, ANIM/ANMF, and huge-dimension WebP streams via WIC.
- `crates/al-hle/src/mfplat_opus.rs`:
  - `entry746_opus_internal_hardening_regressions`: direct unit regressions for `EcDec`, `parse_opus_tags`, `parse_packet_frames`, `OpusDecoderState`, `decode_demuxed_opus_sample_with_discard`, and `CeltDecoder::decode_frame`.

## Files Changed
- `crates/al-hle/src/mfplat_opus.rs`
- `crates/al-hle/src/mfplat_opus_celt.rs`
- `crates/al-hle/src/mfplat_ogg_flac.rs`
- `crates/al-hle/src/wic_webp.rs`
- `crates/al-hle/src/wic_webp_vp8.rs`
- `crates/al-hle/tests/entry746_opus_flac_webp_fuzz_hardening.rs`
- `docs/devlog/entries/0746_m13_harden_opus_flac_webp_decoders_fuzz.md`

## Verification
- `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry746_opus_flac_webp_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.62s).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry746_opus_flac_webp_fuzz_hardening -j 2`: PASS (3 passed, 0 failed in 0.41s).
  - `cargo test -p al-hle -j 2 --lib mfplat_opus`: PASS (21 passed, 0 failed, 1 ignored in 0.05s).
  - `cargo test -p al-hle -j 2 --lib mfplat_ogg_flac`: PASS (3 passed, 0 failed in 0.03s).
  - `cargo test -p al-hle -j 2 --lib wic_webp`: PASS (9 passed, 0 failed in 0.08s).
- `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-746`: PASS.
- `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-746`: PASS.
