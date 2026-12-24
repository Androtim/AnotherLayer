# Entry #807: M13 Deep Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `mfplat_mft`, `mfplat_av1`/`mfplat_av1_inter`, `mfplat_hevc`, and `mfplat_vp9`

**Date:** 2026-12-24
**Branch:** `entry807-m13-harden-mft-av1-hevc-vp9-deep-fuzz`
**Milestone:** M13 (deep defensive hardening across Media Foundation transforms, SinkWriter, AV1, HEVC/H.265, and VP9 video decoders, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

1. **`crates/al-hle/src/mfplat_mft.rs` (5 bugs fixed):**
   - Added `MF_MAX_BUFFER_BYTES` amplification bounds in `decode_pcm_to_f32` (preventing 64 MiB U8 PCM from allocating 256 MiB of `f32`) and checked multiplication + buffer cap in `encode_f32_to_pcm`.
   - Added a `MAX_SAMPLE_BUFFERS` (1,024) cap in `extract_sample_bytes_and_attrs` as defense-in-depth against pathological multi-buffer samples.
   - Added a `MAX_MFT_OUTPUT_BUFFERS` (64) upper bound on `c_output_buffer_count` in `mf_mft_process_output_impl`.
   - Added `push_bounded_pending_frame` enforcing `MAX_MFT_PENDING_FRAMES` (64) and `MF_MAX_BUFFER_BYTES` across `h264_pending`, `hevc_pending`, `av1_pending`, and `vp9_pending` queues in both `ProcessOutput` and `MFT_MESSAGE_COMMAND_DRAIN`.
   - Added `MF_MAX_BUFFER_BYTES` total-size validation in `build_wav_container`, `MAX_SINK_WRITER_SAMPLES` (1,000,000) in `mf_sw_write_sample_impl`, and buffer reclamation (`clear` + `shrink_to_fit`) in `mf_sw_finalize_impl`.

2. **`crates/al-hle/src/mfplat_av1.rs` (4 bugs fixed):**
   - Fixed a Superres out-of-bounds slice panic across `apply_superres`, `apply_loop_restoration`, and `slot_to_decoded_frame`: when `upscaled_width > frame_width`, `apply_superres` previously skipped upscaling whenever `up_w > stride`, leaving `st.planes` narrower than `upscaled_width` and causing `slot_to_decoded_frame` and `apply_loop_restoration` to slice past the end of the plane buffer. `apply_superres` now reallocates the plane to `new_stride = up_w.max(old_stride)` and updates `st.w_y` / `st.w_uv`, while `apply_loop_restoration` validates `pre_cdef` length parity and `slot_to_decoded_frame` clamps dimensions against actual strides/heights.
   - Fixed a 32 GiB MP4 `stsz` OOM bomb in `parse_mp4_av1_frames` where `def_sz != 0` with `count = u32::MAX` called `stsz.resize(count, def_sz)` unconditionally. Enforced `MAX_MP4_SAMPLES` (65,536), checked offset/length arithmetic on `stsd`/`stsz`/`stco`/`co64`/`stsc`, and capped total extracted sample bytes to `MAX_CONTAINER_TOTAL_BYTES` (64 MiB) in both `parse_mp4_av1_frames` and `parse_webm_av1_frames`.
   - Fixed a `show_existing_frame` temporal-unit OOM amplification bomb in `decode_temporal_unit` by capping emitted frames per temporal unit at `MAX_FRAMES_PER_TU` (16).
   - Replaced `sz as usize` with `usize::try_from(sz)` in `parse_obus` for clean LEB128 size handling on all targets.

3. **`crates/al-hle/src/mfplat_av1_inter.rs` (4 bugs fixed):**
   - Fixed an `inter_convolve_2d` OOM bomb and `i32` overflow panic on extreme reference scaling ratios by enforcing AV1 Spec Section 5.9.8 reference scaling bounds (`[1/16, 2]`), validating non-zero dimensions and plane sizes, computing `inter_h` in `i64` with a `<= 2048` cap, and using `i64` / saturating coordinate math for `base_x`, `base_y`, `sx`, and `sy`.
   - Hardened `round2_signed_i64` against `n >= 63` shift overflow and `i64::MIN` negation overflow, and added `round2_signed_i128` for `estimate_local_warp` so large determinant products and translation offsets (`vx`/`vy`) never overflow.
   - Hardened `warp_plane` with plane-size validation and saturating coordinate additions on extreme `gm.params`.
   - Added reference-frame index and `saved_ref_frames` / `saved_mvs` bounds checks in `predict_inter_block` and `project`.

4. **`crates/al-hle/src/mfplat_hevc.rs` (4 bugs fixed):**
   - Fixed `i32` addition overflow panics in `HevcPicture::new` and weighted prediction by enforcing ITU-T H.265 ranges on `cb_qp_offset`/`cr_qp_offset` (`-12..=12`), `beta_offset_div2`/`tc_offset_div2` (`-6..=6`), and `delta_lw`/`delta_cw` (`-128..=127`) in `Pps::parse`, `SliceHeader::parse`, and `parse_pred_weight_list`, plus saturating crop/QP math in `HevcPicture::new`.
   - Fixed an `i32` multiplication overflow panic in `build_ref_lists` on hostile long-term RPS `delta_poc_msb_cycle_lt * max_poc_lsb` and short-term POC offsets using wrapping arithmetic.
   - Enforced `MAX_HEVC_NAL_BYTES` (32 MiB) in `decode_nal`, `MAX_HEVC_NALS_PER_AU` (4,096) and `MAX_HEVC_OUTPUT_QUEUE` (32) in `decode_annex_b_au` / `decode_mp4_sample`, and `MAX_HEVC_DPB_SIZE` (16) in `finalize_current_pic`.
   - Hardened `mc_luma_plane` and `mc_chroma_plane` with plane-size guards and saturating motion-vector coordinate arithmetic.

5. **`crates/al-hle/src/mfplat_vp9.rs` (3 bugs fixed):**
   - Fixed premature decoder state corruption and buffer allocation on truncated/malformed VP9 frame headers in `decode_frame`: mutable header/config fields are now snapshotted and restored on parse failure, and `compute_image_size` / `setup_past_independence` are deferred until after `tile_start <= data.len()` and `BoolDecoder::new` succeed.
   - Enforced `MAX_VP9_PACKET_BYTES` (32 MiB) and the 8-frame Annex-B superframe cap in `decode_packet` and `decode_frame`.
   - Added zero-dimension and destination-slice bounds guards in `predict_inter`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 8 integration tests (4 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry807_mft_av1_hevc_vp9_deep_fuzz_hardening.rs`, plus 3 direct internal unit tests in `mfplat_av1.rs`, `mfplat_hevc.rs`, and `mfplat_vp9.rs`:

- `entry807_mft_buffer_count_cap_output_bounds_and_sink_writer_guards`
- `entry807_av1_superres_oob_and_show_existing_cap_via_mft`
- `entry807_hevc_pps_qp_offset_overflow_and_nal_cap_via_mft`
- `entry807_vp9_truncated_header_state_isolation_and_superframe_via_mft`
- `entry807_fuzz_1000_mft_sinkwriter_attributes_ops` (1,000/1,000 ok)
- `entry807_fuzz_1000_av1_obu_inter_superres_mft` (1,000/1,000 ok)
- `entry807_fuzz_1000_hevc_annexb_hvcc_slices_mft` (1,000/1,000 ok)
- `entry807_fuzz_1000_vp9_superframe_tiles_inter_mft` (1,000/1,000 ok)
- `mfplat_av1::tests::entry807_av1_mp4_stsz_oom_bomb_rejected`
- `mfplat_hevc::tests::entry807_hevc_nal_size_cap_and_lt_poc_wrapping`
- `mfplat_vp9::tests::entry807_vp9_truncated_header_preserves_decoder_state`

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry807_mft_av1_hevc_vp9_deep_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry807_mft_av1_hevc_vp9_deep_fuzz_hardening --test entry741_av1_hevc_vp9_fuzz_hardening -j 2 -- --nocapture`: PASS (8/8 + 3/3 = 11/11).
  - `cargo test -p al-hle --test entry745_tls13_oleaut32_mfplat_mft_fuzz_hardening -j 2 -- mfplat_mft --nocapture`: PASS (1/1).
  - `cargo test -p al-hle --lib -j 2 -- mfplat_mft mfplat_av1 mfplat_hevc mfplat_vp9`: PASS (34/34).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo clippy -p al-hle --test entry807_mft_av1_hevc_vp9_deep_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry807_mft_av1_hevc_vp9_deep_fuzz_hardening --test entry741_av1_hevc_vp9_fuzz_hardening -j 2 -- --nocapture`: PASS (8/8 + 3/3 = 11/11).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-807`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-807`: PASS.
