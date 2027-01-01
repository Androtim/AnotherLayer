# Entry #848: M13 Deep Security/Memory-Safety Hardening & 4x 1,000-Case Fuzz Harnesses for Codec Entropy Coders, Video Color, and `d3d11on12_d2d`

**Date:** 2027-01-01
**Branch:** `entry848-m13-harden-codec-entropy-d3d11on12-fuzz`
**Milestone:** M13 (deep security, bounds, arithmetic-overflow, NaN/Inf, alignment, and COM lifecycle hardening across `mfplat_h264_cabac`, `mfplat_h264_high`, `mfplat_hevc_cabac`, `mfplat_av1_ec`, `mfplat_opus_silk`, `mfplat_video_color`, and `d3d11on12_d2d`, backed by unit hardening tests, targeted regression suites, and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Hardening fixes landed across all 7 targeted modules:

1. **`crates/al-hle/src/mfplat_h264_cabac.rs`:**
   - Guarded `CabacDecoder` initialization, bit-position advancement, and byte-alignment math with `checked_add`, `checked_mul`, and `saturating_add` so malformed bitstreams cannot overflow `bit_pos` or output byte lengths.
   - Validated `ctx_idx` ranges (including rejecting gap indices `[276..399)` and `>= 436`) and guarded `decode_terminate` so draining `cod_i_range` below `2` returns an error cleanly without underflow or infinite loops.
   - Added checked bounds on `max_num_coeff`, `start_idx`, and `scan_pos` in residual coefficient decoding, plus unit test `entry848_h264_cabac_bounds_overflow_and_terminate_hardening`.

2. **`crates/al-hle/src/mfplat_h264_high.rs`:**
   - Hardened `ResolvedScalingMatrices`, `dequant_idct8x8_add`, and `predict_intra_8x8` with checked destination plane bounds (`checked_add` / `checked_mul` against `stride` and plane length).
   - Clamped `qp` to `0..=51` and switched residual accumulation to `i64` saturating arithmetic clamped to `0..=255` so extreme coefficients or quantization parameters never overflow or panic.
   - Added unit test `entry848_h264_high_scaling_idct_and_intra8x8_hardening`.

3. **`crates/al-hle/src/mfplat_hevc_cabac.rs`:**
   - Hardened `HevcCabacDecoder` renormalization, `decode_decision`, and `decode_terminate` with saturating range subtraction and bounded bit/byte consumption so corrupt `CabacState` or zero `ivl_curr_range` values cannot underflow or hang.
   - Clamped `log2_trafo_size` to `2..=5`, guarded syntax helper parameters, and bounds-checked 4x4 coordinates in `sig_coeff_ctx_idx`.
   - Added unit test `entry848_hevc_cabac_bounds_shift_and_terminate_hardening`.

4. **`crates/al-hle/src/mfplat_av1_ec.rs`:**
   - Widened `inverse_recenter` and `Av1BitReader` signed/unsigned subexponential and recentered decoding math to `i64` clamped to `i32::MIN..=i32::MAX`, preventing signed overflow on adversarial inputs.
   - Guarded `Av1BitReader` bit-position calculations (`checked_mul(8)`, `checked_sub`, `saturating_sub`/`saturating_add`) and `Av1SymbolDecoder::symbol_max_bits` updates with saturating arithmetic.
   - Added unit test `entry848_av1_ec_bitreader_and_symbol_decoder_hardening`.

5. **`crates/al-hle/src/mfplat_opus_silk.rs`:**
   - Bounded `SilkDecoder` output interleaving to `out_pcm` capacity and guarded oversized or zero `frame_samples_48k` inputs against panics and OOM.
   - Sanitized all floating-point outputs across `nlsf2a`, `reconstruct_channel`, `resample_to_48k` (with `factor.clamp(1, 6)`), stereo mixing, and PCM interleaving so `NaN` and `Inf` values are never emitted, and switched integer LPC/residual updates to saturating arithmetic.
   - Added unit test `entry848_opus_silk_bounds_resampler_and_finiteness_hardening`.

6. **`crates/al-hle/src/mfplat_video_color.rs`:**
   - Hardened `VideoPixelFormat::default_stride` to return `0` on `u32` overflow instead of silently truncating.
   - Sanitized `ycbcr_norm_to_rgb_norm` and `srgb_to_linear_f64` against `NaN` and `Inf` inputs so outputs are always finite and clamped to `[0.0, 1.0]`.
   - Added unit test `entry848_video_color_nan_inf_and_default_stride_overflow_hardening`.

7. **`crates/al-hle/src/d3d11on12_d2d.rs`:**
   - Added a live-object registry (`live_d11_d2d_objects()`) checked in `d11_qi_impl` and `d11_release_impl` before dereferencing COM objects, preventing access violations on bogus canonical pointers and use-after-free on double-Release.
   - Guarded `add_ref_saturating` against `cur == 0` refcount resurrection and bounded `is_valid_slice_range` by `isize::MAX`.
   - Replaced aligned raw pointer reads in `d3d11on12_release_wrapped_resources_impl` and `d2d_dc_draw_text_impl` with `ptr::read_unaligned`, tightened COM creation/out-pointer checks across D3D11On12/D2D/DWrite entrypoints, and sanitized `font_size` against `NaN`/`Inf` in `dwrite_create_text_format_impl`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 6 integration tests (2 targeted regression suites + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics and zero leaked COM objects) in `crates/al-hle/tests/entry848_codec_entropy_d3d11on12_fuzz_hardening.rs`:

- `regression_codec_entropy_and_video_processor_malformed_inputs`
- `regression_d3d11on12_d2d_unaligned_pointers_double_release_and_nan_safety`
- `fuzz_1000_h264_cabac_and_high_profile_entropy` (1,000/1,000 ok)
- `fuzz_1000_hevc_cabac_and_av1_entropy_coder` (1,000/1,000 ok)
- `fuzz_1000_opus_silk_and_video_color_conversion` (1,000/1,000 ok)
- `fuzz_1000_d3d11on12_d2d_dwrite_com_abi` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`):**
  - `cargo clippy -p al-hle --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry848_codec_entropy_d3d11on12_fuzz_hardening -j 3`: PASS (6/6).
  - `cargo test -p al-hle --test entry807_mft_av1_hevc_vp9_deep_fuzz_hardening --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening --test entry845_d3d12_d3d11_dwrite_mfplat_com_fuzz_hardening -j 3`: PASS (8/8, 9/9, 8/8).
  - `cargo test -p al-hle --lib -j 3 -- entry848_ mfplat_video_color:: d3d11on12_d2d:: mfplat_h264_cabac:: mfplat_h264_high:: mfplat_hevc_cabac:: mfplat_av1_ec:: mfplat_opus_silk::`: PASS (16/16).
- **WSL (`1.100.1`, `/home/androtim/al-cache/target-wsl-slot1`, `CARGO_INCREMENTAL=0`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry848_codec_entropy_d3d11on12_fuzz_hardening --test entry807_mft_av1_hevc_vp9_deep_fuzz_hardening --test entry810_dstorage_winsock_webp_opus_flac_fuzz_hardening --test entry845_d3d12_d3d11_dwrite_mfplat_com_fuzz_hardening -j 3`: PASS (6/6, 8/8, 9/9, 8/8).
  - `cargo test -p al-hle --lib -j 3 -- entry848_ mfplat_video_color:: d3d11on12_d2d:: mfplat_h264_cabac:: mfplat_h264_high:: mfplat_hevc_cabac:: mfplat_av1_ec:: mfplat_opus_silk::`: PASS (16/16).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-848`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-848`: PASS.
