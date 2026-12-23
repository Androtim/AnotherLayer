# Entry #702: M13 Hardening for Media Foundation MP4, EBML/WebM, and AVI Demuxers

## Summary

Audited and hardened the built-from-scratch Media Foundation container demuxers (`crates/al-hle/src/mfplat_demux.rs`, `crates/al-hle/src/mfplat_ebml.rs`, and `crates/al-hle/src/mfplat_avi.rs`) against malformed, truncated, and adversarial media inputs for M13 and M15 Windows desktop and interactive application compatibility.

### `MP4` / `ISOBMFF` and `Y4M` (`crates/al-hle/src/mfplat_demux.rs`)

- **Table allocation and track count caps:**
  - Enforced `MAX_MP4_SAMPLES_PER_TRACK` (`1_000_000`) on `parse_stts`, `parse_ctts`, `parse_stsc`, `parse_chunk_offsets` (`stco` and `co64`), and `parse_stss` to match `parse_stsz` and prevent unbounded heap allocation on crafted sample tables.
  - Added `MAX_MP4_TRACKS` (`64`) cap while iterating `trak` boxes inside `parse_mp4`.
- **Checked offset and timestamp arithmetic:**
  - Replaced unchecked `off + 2`, `off + 4`, and `off + 8` slice bounds calculations in `read_u16_be`, `read_u32_be`, `read_u64_be`, and `read_fourcc` with `checked_add`.
  - Clamped `ticks_to_100ns` to `u64::MAX`, `signed_ticks_to_100ns` to `i64::MIN..=i64::MAX`, and sample timestamp/duration casts in `parse_trak` to `i64::MAX` so extreme timescales or deltas saturate cleanly instead of wrapping negative.
- **UTF-8 safety in `parse_y4m`:**
  - Replaced `token.split_at(1)` (which panicked on multi-byte UTF-8 header tokens) with `token.chars()` parsing.
- **New unit and fuzz tests:**
  - `mp4_box_header_edge_cases_and_depth_cap`: verifies rejection of invalid box sizes (`2..8`), truncated or overflowing `size == 1` 64-bit `largesize` headers, `size == 0` EOF-extending box handling, and `MAX_BOX_DEPTH` enforcement.
  - `mp4_table_caps_and_overflow_guards`: verifies caps across `stts`/`ctts`/`stsz`/`stsc`/`stco`/`co64`/`stss`, zero-count and non-increasing `stsc` rejection, saturating timestamp helpers, and multi-byte UTF-8 `parse_y4m` safety.
  - `mp4_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `parse_mp4` and `parse_y4m` on mutated and truncated inputs with zero panics.

### `WebM` / `MKV` EBML (`crates/al-hle/src/mfplat_ebml.rs`)

- **Sub-slice window bounds enforcement:**
  - Scoped `read_ebml_id`, `read_ebml_size`, and Xiph/EBML lacing reads in `next_known_element`, `parse_laced_frames`, `emit_block_samples`, `parse_cluster`, and `parse_ebml` to `&bytes[..end]` / `&bytes[..payload_end]` / `&bytes[..block_end]` so truncated elements cannot read past their declared container boundary into sibling elements.
- **Checked header and timestamp arithmetic:**
  - Used `checked_add` for `header_pos` and `payload_start` in `emit_block_samples`.
  - Replaced unchecked `i128` addition/multiplication in `emit_block_samples`, `parse_block_group`, and `finalize_track` with saturating arithmetic so extreme `TimestampScale`, `BlockDuration`, or `default_duration_ns` values cannot panic on overflow.
- **New unit and fuzz tests:**
  - `ebml_truncated_lacing_and_timestamp_overflow_guards`: verifies Xiph and EBML lacing boundary checks against `payload_end`, truncated track-number VINT rejection against `block_end`, invalid leading-zero and oversized VINT IDs, zero track-number rejection, and extreme `BlockDuration * TimestampScale` safety.
  - `ebml_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `parse_ebml` on mutated and truncated inputs with zero panics.

### `AVI` / `RIFF` (`crates/al-hle/src/mfplat_avi.rs`)

- **Negative seek clamping fix:**
  - Fixed `AviStreamInfo::seek_cursor` to check `pos_100ns <= 0` before casting `pos_100ns as u64`, preventing negative seek targets from wrapping above `duration_100ns` and jumping to end-of-stream.
- **Checked arithmetic and allocation caps:**
  - Replaced unchecked `off + 2` / `off + 4` in `read_u16_le`, `read_u32_le`, `read_i32_le`, and `read_fourcc` with `checked_add`.
  - Hardened `parse_idx1_keyframes` with `checked_add(4)` before slicing and capped processed index entries at `MAX_AVI_CHUNKS`.
  - Replaced unchecked `.sum()` on `total_audio_bytes` in the compressed WAV path with `try_fold` using `checked_add` and bounded it by `MF_MAX_BUFFER_BYTES`.
  - Added an explicit `effective_align == 0` guard and clamped video frame timestamps/durations to `i64::MAX`.
- **New unit and fuzz tests:**
  - `avi_malformed_and_truncated_headers_fail_safely`: expanded with negative `seek_cursor` clamping checks, odd-size chunk advancement in `scan_movi_list`, `MAX_AVI_LIST_DEPTH` enforcement, and `idx1` offset-overflow safety.
  - `avi_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `parse_avi` on mutated and truncated inputs with zero panics.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only filesystem hard-linking notices).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib mfplat_demux -- --nocapture`: 3 passed, 0 failed (0.01s).
  - `cargo test -p al-hle --lib mfplat_ebml -- --nocapture`: 19 passed, 0 failed (1.83s).
  - `cargo test -p al-hle --lib mfplat_avi -- --nocapture`: 4 passed, 0 failed (0.04s).
  - `cargo test -p al-hle --lib -q`: 1155 passed, 0 failed, 1 ignored (12.21s).
- **Policy and devlog checks:**
  - `cargo run -p xtask -- policy`: PASS (1326 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
