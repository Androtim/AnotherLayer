# Entry #708: M13 Hardening for Media Foundation Vorbis Decoder and Video Color Conversion

## Summary

Audited and hardened the built-from-scratch Media Foundation Vorbis I audio decoder (`crates/al-hle/src/mfplat_vorbis.rs`) and video color converter (`crates/al-hle/src/mfplat_video_color.rs`) against malformed, truncated, and extreme inputs for M13 Windows desktop and interactive application compatibility. Zero external crates were added.

### Vorbis I Decoder (`crates/al-hle/src/mfplat_vorbis.rs`)

- **Bounds and overflow guards in spec helpers:**
  - Guarded `vorbis_low_neighbor` and `vorbis_high_neighbor` with `.get(x)` so out-of-range indices return `0` without panicking.
  - Promoted `vorbis_render_point` and `vorbis_render_line` arithmetic to `i64` with explicit clamping to `i32::MIN..=i32::MAX` and a guard for `i64::MIN / -1`.
- **Checked bitstream, codebook, and framing arithmetic:**
  - Switched `VorbisBitReader::remaining_bits` to `saturating_mul` / `saturating_sub`, and `VorbisBitReader::read_bytes` to `checked_mul`, `checked_add`, and `.get(...)`.
  - Used `checked_mul` for codebook quantization bit-length checks in `VorbisCodebook::parse`.
  - Replaced direct indexing in `VorbisCodebook::decode_scalar` and `VorbisCodebook::unpack_entry` with `.get(...)`.
  - Switched `Floor1::decode_curve` multiplier scaling to `saturating_mul` and checked `hx >= 0` before casting to `usize`.
  - Hardened `unpack_vorbis_headers_blob` with `checked_add` for the trailing `[u32_le, pkt]` length check.
- **IMDCT, decode output, and sample-table bounds:**
  - Checked `m.checked_mul(2)` in `vorbis_imdct` and `out_frames.checked_mul(channels)` in `VorbisDecoder::decode_packet_f64`.
  - Sanitized non-finite output samples (`NaN` / `Inf`) to `0.0` before returning from `VorbisDecoder::decode_packet_f64`.
  - Hardened `decode_ogg_vorbis_sample` with `checked_add` and `.get(...)` for all `packet_arena` slices (both `NativeVorbis` passthrough and pre-roll/decode paths) and `checked_mul` for `sample_count * channels`.
- **New unit and fuzz tests:**
  - `vorbis_edge_cases_neighbors_render_headers_and_sample_bounds`: covers out-of-bounds neighbor lookups, extreme `i32::MIN`/`i32::MAX` line and point rendering, invalid identification/comment headers, oversized `[u32_le]` header blobs, overflowing `VorbisSampleIndex` ranges, and `NaN`/`Inf` PCM sanitization.
  - `vorbis_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `parse_vorbis_id_header`, `parse_vorbis_comment_header`, `unpack_vorbis_headers_blob`, `VorbisHeaders::parse` (raw random and mutated valid setup headers), `packet_blocksize`, and `VorbisDecoder::decode_packet_f64` with zero panics and finite-only outputs on `Ok`.

### Video Color Converter (`crates/al-hle/src/mfplat_video_color.rs`)

- **Validate input buffers before allocating output (prevents OOM):**
  - Replaced upfront `alloc_rgb_output` with `validate_output_params` across `convert_p01x_to_rgb`, `convert_nv12_to_rgb`, `convert_packed_422_to_rgb`, `convert_planar_420_to_rgb`, `convert_planar_420_planes_to_rgb`, and `convert_ayuv_to_rgb`.
  - Output buffers are now allocated only after dimension, format, stride, overflow, and input-length checks succeed, so huge dimensions with tiny input buffers fail cleanly with `BufferTooSmall` instead of attempting multi-gigabyte allocations.
- **Eliminated `i32::MIN` stride negation overflow:**
  - Added internal `convert_planar_420_planes_impl` taking `(abs_stride: usize, bottom_up: bool)` directly so `convert_planar_420_to_rgb` never casts `usize` back to `i32` or negates `i32::MIN`.
  - Replaced `saturating_mul` plane-size checks in `convert_planar_420_planes_to_rgb` with `checked_mul(...).ok_or(VideoColorError::BufferTooSmall)?`.
- **New unit and fuzz tests:**
  - `edge_cases_i32_min_stride_0x0_1x1_odd_truncated_and_overflow`: covers `0x0`, `0x4`, `4x0`, `u32::MAX x 2`, `100_000 x 100_000` with tiny input, `i32::MIN` stride across all 9 YUV formats and the separate planar API, `1x1` and odd dimensions (`3x5`, `5x3`) across all 4 RGB outputs, 1-byte truncation checks, and `f32_to_f16_bits` / `f16_bits_to_f32` special values (`NaN`, `-NaN`, `Inf`, `-Inf`, subnormals, `f32::MAX`, `f32::MIN`).
  - `video_color_malformed_fuzz_1000_iterations_no_panic`: deterministic 1,000-iteration xorshift64 fuzz harness exercising `frame_byte_size_with_stride`, `convert_video_frame`, `convert_planar_420_planes_to_rgb`, and `f32_to_f16_bits` across random formats, matrices, ranges, upsampling modes, dimensions, signed strides, and buffer lengths with zero panics and zero OOM.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only filesystem hard-linking notices).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle -j 2 --lib mfplat_vorbis`: 7 passed, 0 failed (10.59s).
  - `cargo test -p al-hle -j 2 --lib mfplat_video_color`: 9 passed, 0 failed (0.01s).
  - `cargo run -p xtask -- policy` and `cargo run -p xtask -- devlog-check`: verified below before local commit.
