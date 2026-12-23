# Entry #705: M13 Hardening for Media Foundation AAC, MP3, and ADPCM/G.711 Audio Decoders

## Summary

Audited and hardened the built-from-scratch Media Foundation audio decoders (`crates/al-hle/src/mfplat_aac.rs`, `crates/al-hle/src/mfplat_mp3.rs`, and `crates/al-hle/src/mfplat_adpcm.rs`) against malformed, truncated, and adversarial audio inputs for M13 and M15 Windows desktop and interactive application compatibility. Zero external crates were added.

### `AAC-LC` (`crates/al-hle/src/mfplat_aac.rs`)

- **Negative seek clamping fix:**
  - Fixed `ParsedAdtsAac::seek_frame` to check `pos_100ns <= 0` before casting `pos_100ns as u64`, preventing negative seek targets from wrapping above `duration_100ns` and jumping to end-of-stream.
- **Checked bitstream, box, and section arithmetic:**
  - Switched `AacBitReader::bits_remaining`, `bits_read`, and `skip_bits` to saturating arithmetic.
  - Hardened `extract_mp4_aac_configs` (`read_u32_be`, `iter_boxes`, `parse_esds_payload`) with `checked_add` and `saturating_add` before slice indexing and loop advancement.
  - Hardened `skip_id3v2_prefix` to reject `0xFF` version bytes and use `checked_add` when skipping ID3v2 tags and footers.
  - Replaced unchecked `k + sect_len > ics.max_sfb` with `k.checked_add(sect_len).map_or(true, |end| end > ics.max_sfb)` (MSRV 1.80 compatible).
  - Replaced `q.abs()` with `q.unsigned_abs()` in inverse quantization so `i32::MIN` cannot panic, and added explicit codebook range rejection (`cb == 0 || cb > 11`) in `decode_spectral_tuple`.
  - Replaced direct indexing in `AacHuffmanTable::decode` and `TnsData::apply` with checked `.get(...)` lookups, and added `checked_add` bounds checks in `decode_adts_aac_frame` and `decode_mp4_aac_sample`.
  - Used saturating arithmetic for `ID_DSE` and `ID_FIL` escape lengths and clamped `parse_adts_aac` timestamps/durations to `i64::MAX`.
- **Finite-output numerical guards:**
  - Reset TNS filter output and delay state to `0.0` if an all-pole IIR step produces a non-finite value.
  - Clamped PNS and Intensity Stereo gain exponents to `-120.0..=120.0` to prevent overflow to `inf` or `NaN`.
  - Sanitized non-finite samples to `0.0` when interleaving output in `AacDecoder::decode_raw_data_block_f64`.
- **New unit and fuzz tests:**
  - `aac_seek_and_header_overflow_guards`: verifies negative `seek_frame` clamping, invalid/non-synchsafe ID3v2 handling, short ADTS `frame_length` rejection, invalid codebook rejection, and out-of-bounds frame index errors.
  - `aac_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `AudioSpecificConfig::parse`, `parse_aac_user_data`, `AdtsFrameHeader::parse`, `is_adts_aac_bytes`, `parse_adts_aac`, `extract_mp4_aac_configs`, and `AacDecoder::decode_raw_data_block_f64` with zero panics and finite-only outputs on `Ok`.

### `MP3` (`crates/al-hle/src/mfplat_mp3.rs`)

- **Negative seek clamping fix:**
  - Fixed `ParsedMp3::seek_frame` to check `pos_100ns <= 0` before casting `pos_100ns as u64`.
- **Intensity stereo numerical guard and checked lookups:**
  - Guarded `process_stereo` intensity stereo panning calculation against `1.0 + tan(...)` approaching zero or non-finite values, clamping `k` to `0.0..=1.0`.
  - Replaced direct `self.nodes[cur]` indexing in `HuffTrie::decode_pair` and `Count1Trie::decode_quad` with `.get(cur)?`.
  - Clamped `parse_mp3` timestamps/durations to `i64::MAX`, sanitized non-finite outputs in `Mp3Decoder::decode_frame_f64`, and added `checked_add` bounds checks in `decode_parsed_mp3_frame`.
- **New unit and fuzz tests:**
  - `mp3_seek_id3_vbr_and_is_stereo_guards`: verifies negative `seek_frame` clamping, non-synchsafe/invalid ID3v2 stops, truncated Xing header handling, finite output under extreme MPEG-2 LSF intensity stereo `is_pos` values, and out-of-bounds frame index rejection.
  - `mp3_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `skip_id3v2_tags`, `Mp3FrameHeader::parse`, `parse_vbr_header`, `is_mp3_bytes`, `parse_mp3`, and `Mp3Decoder::decode_frame_f64` with zero panics and finite-only outputs on `Ok`.

### `MS-ADPCM`, `IMA-ADPCM`, and `G.711` (`crates/al-hle/src/mfplat_adpcm.rs`)

- **Delta adaptation overflow fix:**
  - Fixed `decode_ms_adpcm_block` to compute `next_delta` in `i64` and clamp to `16..=i64::from(i32::MAX)`. Previously, consecutive `0x8` nibbles (adaptation factor `768 / 256 = 3x`) could overflow `i32` and panic in debug builds.
- **Allocation caps and checked indexing:**
  - Added `checked_mul` and `MF_MAX_BUFFER_BYTES` checks before `out.reserve(...)` in both `decode_ms_adpcm_block` and `decode_ima_adpcm_block`.
  - Used `checked_add` for MS-ADPCM coefficient table byte-length validation in `ParsedCompressedWav::parse_chunks`.
  - Clamped `target_frame` to `usize::MAX` in `ParsedCompressedWav::seek_cursor`.
  - Switched byte/block slicing in `ParsedCompressedWav::read_decoded_chunk` to `checked_mul` / `checked_add` and `.get(...)`.
- **New unit and fuzz tests:**
  - `adpcm_edge_cases_and_delta_overflow_guards`: verifies 32 consecutive `0x8` nibbles in MS-ADPCM without overflow, invalid channel/block/coef counts, `pred >= coefs.len()` clamping, IMA-ADPCM `step_index = 255` clamping and partial trailing chunks, `block_align == 0` rejection, and G.711 A-law/mu-law mismatched `block_align` rejection.
  - `adpcm_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `ParsedCompressedWav::parse_chunks`, `seek_cursor`, `read_decoded_chunk`, `decode_ms_adpcm_block`, and `decode_ima_adpcm_block` across all four format tags with zero panics.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only filesystem hard-linking notices).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib mfplat_aac -- --nocapture`: 9 passed, 0 failed (0.02s).
  - `cargo test -p al-hle --lib mfplat_mp3 -- --nocapture`: 6 passed, 0 failed (0.91s).
  - `cargo test -p al-hle --lib mfplat_adpcm -- --nocapture`: 6 passed, 0 failed (0.07s).
