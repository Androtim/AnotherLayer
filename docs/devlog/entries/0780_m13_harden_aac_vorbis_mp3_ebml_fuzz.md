# Entry 0780: M13 Harden AAC, Vorbis, MP3 Audio Decoders and EBML Container Parser + 4x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-24
**Branch:** `entry780-m13-harden-aac-vorbis-mp3-ebml-fuzz`
**Milestone:** M13 (Hardening of AAC-LC, Vorbis I, MP3 audio decoders and MKV/WebM EBML container parser in `crates/al-hle`)

## Summary

Audited four Media Foundation media codec and container modules in `crates/al-hle/src/` (`mfplat_aac.rs`, `mfplat_vorbis.rs`, `mfplat_mp3.rs`, and `mfplat_ebml.rs`) for panics, integer overflows and underflows, divide-by-zero, out-of-bounds indexing, unbounded allocations, and CPU or memory amplification attacks on malformed inputs. Fixed every real bug uncovered using checked arithmetic, strict global memory and work caps, and clean `Result` error returns, keeping zero external crates and preserving all existing tests. Added `crates/al-hle/tests/entry780_aac_vorbis_mp3_ebml_fuzz_hardening.rs` with targeted regression tests for every bug fixed plus four deterministic 1,000-case `SplitMix64` fuzz harnesses (4,000 total fuzz cases).

## Key Hardening Fixes

### AAC-LC Decoder (`crates/al-hle/src/mfplat_aac.rs`)
- Fixed two hostile-bitstream CPU spin loops in `ChannelStream::parse` (`section_data`): rejected zero-length sections (`sect_len == 0`, which previously left `k` unchanged and spun until EOF on zero-filled frames) and checked `k.saturating_add(sect_len) > ics.max_sfb` inside the escape-value loop (stopping `0xFF` escape storms after at most 18 iterations instead of 170,000+ iterations).
- Hardened `build_aac_window` to cap window lengths at `4096` and handle `n == 0` and `n == 1` cleanly without OOM or `0.0 / 0.0` `NaN` in the KBD branch, and switched `aac_imdct` to `spec.len().checked_mul(2)`.
- Hardened `AudioSpecificConfig::from_params` to reject sample rates above the 24-bit AAC limit (`0x00FF_FFFF`) instead of silently truncating the upper bits.
- Clamped `AacDecoder::new` overlap-buffer allocation to `MAX_AAC_CHANNELS` and validated `target_channels` against `MAX_AAC_CHANNELS` and `self.overlap.len()` in `decode_raw_data_block_f64` so caller-mutated `AudioSpecificConfig` structs cannot trigger giant allocations or out-of-bounds panics.
- Removed `.expect("initialized above")` from `decode_adts_aac_frame` and `decode_mp4_aac_sample` in favor of explicit error returns.

### Vorbis I Decoder (`crates/al-hle/src/mfplat_vorbis.rs`)
- Fixed an effective infinite hang in `vorbis_lookup1_values` when called with `entries >= 1` and huge `dimensions` (such as `usize::MAX`) by handling `entries == 1` and `base <= 1` in O(1) and using `checked_add` on the upward adjustment loop.
- Fixed a 2.14-billion-iteration no-op loop in `vorbis_render_line` when `x0` is far negative (such as `i32::MIN`) by fast-forwarding past negative coordinates in O(1) using `i128` arithmetic.
- Stopped a ~130,000x memory amplification attack in `VorbisHeaders::parse` (where ~3 KiB of ordered 65,536-entry codebooks could allocate ~402 MiB of Huffman nodes) by enforcing a global `MAX_TOTAL_HUFF_NODES = 512_000` budget across all codebooks in a stream.
- Stopped a 17-billion-iteration CPU amplification attack in `VorbisResidue::decode_into` (combining 65,535-dimension codebooks with 1-bit codewords) by breaking early when `t == 0` during classword unpacking and capping total VQ sample operations per residue call at `MAX_RESIDUE_VQ_OPS = 2_097_152`.
- Replaced unchecked `p0_end + 4` and `p1_end + 4` additions in `unpack_vorbis_headers_blob` with `checked_add(4)` (preventing 32-bit `usize` wraparound panics), enforced `MAX_VORBIS_HEADER_BYTES` in `parse_vorbis_id_header`, validated mutated `VorbisHeaders` channel/blocksize/coupling invariants inside `VorbisDecoder::decode_packet_f64`, and removed `.expect("initialized above")` from `decode_ogg_vorbis_sample`.

### MP3 Decoder (`crates/al-hle/src/mfplat_mp3.rs`)
- Fixed a reachable integer overflow and release-mode out-of-bounds slice panic in `parse_vbr_header` when given a caller-constructed `Mp3FrameHeader` with a huge `side_info_bytes` value by using `checked_add` and `.get(...)` slicing throughout.
- Clamped `rzero` once at the top of `requantize_granule` (`let rzero = rzero.min(576);`) so both short-block and long-block branches enforce the local 576-sample bound.
- Replaced direct `self.nodes[cur]` indexing in `Count1Trie::decode_quad` with `self.nodes.get(cur)?` (matching `HuffTrie::decode_pair`), and removed the last `.expect("checked above")` in `decode_parsed_mp3_frame`.

### MKV / WebM EBML Container Parser (`crates/al-hle/src/mfplat_ebml.rs`)
- Fixed a 1,460x heap memory amplification bug in `parse_laced_frames` fixed-size lacing (`lacing_mode == 2`) where a 7-byte `SimpleBlock` with `rem == 0` and `frame_count == 256` emitted 256 empty `DemuxedSample` entries; `rem == 0` is now rejected cleanly.
- Added a global `MAX_EBML_TOTAL_SAMPLES = 1_000_000` cap across all tracks in `parse_ebml` / `emit_block_samples` (preventing 64 tracks from multiplying the per-track cap by 64x into multi-gigabyte allocations).
- Restricted `sample_discard_padding_ns` allocation in `emit_block_samples` to `TRACK_TYPE_AUDIO` tracks (avoiding wasted resize spikes on video tracks where discard padding is ignored).
- Added sanity caps on `ID_EBML_DOC_TYPE` (64 bytes), `ID_CODEC_ID` (256 bytes), and `ID_CODEC_PRIVATE` (1 MiB), and replaced unchecked `pos + id_len` / `size_pos + size_len` additions with `checked_add` across `next_known_element`, `parse_cluster`, and `parse_ebml`.

## New Tests

- `crates/al-hle/tests/entry780_aac_vorbis_mp3_ebml_fuzz_hardening.rs`:
  - `regression_aac_section_data_zero_len_and_escape_storm_bounded`
  - `regression_aac_window_and_config_bounds`
  - `regression_vorbis_lookup1_values_and_render_line_bounded`
  - `regression_vorbis_codebook_amplification_and_mutated_headers`
  - `regression_mp3_parse_vbr_header_overflow_guard`
  - `regression_ebml_zero_byte_fixed_lacing_and_header_caps`
  - `fuzz_1000_aac_adts_asc_esds_and_raw_block_decoder` (1,000 deterministic cases)
  - `fuzz_1000_vorbis_headers_unpack_and_packet_decoder` (1,000 deterministic cases)
  - `fuzz_1000_mp3_frames_id3_vbr_and_decoder` (1,000 deterministic cases)
  - `fuzz_1000_ebml_mkv_webm_vint_and_lacing_parser` (1,000 deterministic cases)

## Files Changed

- `crates/al-hle/src/mfplat_aac.rs`
- `crates/al-hle/src/mfplat_vorbis.rs`
- `crates/al-hle/src/mfplat_mp3.rs`
- `crates/al-hle/src/mfplat_ebml.rs`
- `crates/al-hle/tests/entry780_aac_vorbis_mp3_ebml_fuzz_hardening.rs`
- `docs/devlog/entries/0780_m13_harden_aac_vorbis_mp3_ebml_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry780_aac_vorbis_mp3_ebml_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry780_aac_vorbis_mp3_ebml_fuzz_hardening -j 2 -- --nocapture`: PASS (10 passed, 0 failed in 0.20s).
  - `cargo test -p al-hle -j 2 --lib mfplat_aac`: PASS (9 passed, 0 failed in 0.01s).
  - `cargo test -p al-hle -j 2 --lib mfplat_vorbis`: PASS (7 passed, 0 failed in 0.06s).
  - `cargo test -p al-hle -j 2 --lib mfplat_mp3`: PASS (6 passed, 0 failed in 0.71s).
  - `cargo test -p al-hle -j 2 --lib mfplat_ebml`: PASS (19 passed, 0 failed in 2.21s).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-780`: PASS (1,537 files scanned).
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-780`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry780_aac_vorbis_mp3_ebml_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry780_aac_vorbis_mp3_ebml_fuzz_hardening -j 2 -- --nocapture`: PASS (10 passed, 0 failed in 0.21s).
  - `cargo test -p al-hle -j 2 --lib mfplat_aac`: PASS (9 passed, 0 failed in 0.02s).
  - `cargo test -p al-hle -j 2 --lib mfplat_vorbis`: PASS (7 passed, 0 failed in 0.06s).
  - `cargo test -p al-hle -j 2 --lib mfplat_mp3`: PASS (6 passed, 0 failed in 0.92s).
  - `cargo test -p al-hle -j 2 --lib mfplat_ebml`: PASS (19 passed, 0 failed in 2.07s).
