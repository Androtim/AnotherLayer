# Entry 0786: M13 Harden BCrypt/Crypt32, ICO/TIFF/JPEG, AVI/ADPCM, and VFS Sandbox + 4x 1,000-Case Fuzz Harnesses

**Date:** 2026-12-24
**Branch:** `entry786-m13-harden-bcrypt-wic-jpeg-tiff-avi-adpcm-vfs-fuzz`
**Milestone:** M13 (Hardening of BCrypt/Crypt32/ASN.1, ICO/TIFF/JPEG decoders, AVI/ADPCM media parsers, and VFS sandbox in `crates/al-hle`)

## Summary

Audited six security-sensitive modules in `crates/al-hle/src/` (`bcrypt_crypt32.rs`, `wic_ico_tiff.rs`, `wic_jpeg.rs`, `mfplat_avi.rs`, `mfplat_adpcm.rs`, and `vfs.rs`) for panics, integer overflows and underflows, divide-by-zero, out-of-bounds indexing, path-traversal and device-namespace escapes, and CPU or memory amplification bombs. Fixed every real bug found with checked or saturating arithmetic, strict allocation and work caps, and clean error returns, while keeping zero external crates and preserving all existing tests. Added `crates/al-hle/tests/entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening.rs` with six targeted regression tests covering every bug fixed plus four deterministic 1,000-case `SplitMix64` fuzz harnesses (4,000 total fuzz cases).

## Key Hardening Fixes

### Crypto, DPAPI, and ASN.1 DER / X.509 (`crates/al-hle/src/bcrypt_crypt32.rs`)
- Fixed silent 64-bit wraparound in `decode_base128`: `u64::checked_shl(7)` only checks the shift count (`7 < 64`), not whether high bits are shifted out. Replaced it with `val.checked_mul(128)?.checked_add(...)` so base-128 OID subidentifiers overflowing `u64` are rejected cleanly.
- Capped `decode_der_oid` at `MAX_DER_OID_ARCS = 128` to prevent degenerate OID inputs from building oversized strings.
- Hardened `dpapi_protect` and `dpapi_unprotect` to validate `description_utf16` byte length with `checked_mul(2)`, enforce `descr_len + pt_len <= MAX_DPAPI_PAYLOAD_BYTES`, and verify `combined.len() == expected_ct_len` before splitting decrypted buffers.
- Hardened `ParsedX509Cert::parse` to reject trailing garbage inside the explicit `[0]` (`0xA0`) version wrapper.

### WIC ICO / CUR and TIFF Decoders (`crates/al-hle/src/wic_ico_tiff.rs`)
- Fixed a full-dictionary LZW bug in `decompress_tiff_lzw`: when `next_code` reached `4095`, receiving `code == 4095` entered the `code == next_code` branch without inserting entry `4095`, leaving `prev_code = Some(4095)` pointing to an uninitialized table slot. Required `code == next_code && next_code < 4095` so code `4095` returns `WINCODEC_ERR_BADIMAGE`.
- Stopped a tile-overhang and shared-offset decompression bomb in `decode_tiff_page` and `decode_tiff_with_dpi` (where a tiny `16384x1` tiled TIFF with 1,024 tiles of `16x16384` could pass per-tile checks and trigger 2+ GiB of decompression work) by enforcing a cumulative `decompressed_budget` (`WIC_MAX_DECODED_BYTES * 2`) across all tiles and pages, including an upfront O(1) tiled total check before decompressing any tile.
- Added explicit row-length bounds validation to `undo_horizontal_predictor` for both 8-bit and 16-bit paths before slicing rows.
- Exposed `decode_ico` and `decode_tiff_with_dpi` as `pub` so integration fuzz suites can exercise both decoders directly.

### WIC Baseline and Progressive JPEG Decoder (`crates/al-hle/src/wic_jpeg.rs`)
- Fixed a real integer overflow panic in debug builds in `decode_scan` (`coeffs[0] = dc_pred[comp_idx] * i32::from(qtable[0])`), which panicked with `attempt to multiply with overflow` on a ~200-byte 136x8 grayscale JPEG using a 16-bit quantization table (`65535`) and 17 consecutive `+2047` DC deltas. Switched DC/AC dequantization in `decode_scan` and `finalize_progressive_image` to `saturating_mul`.
- Added a `nbits > 15` guard in `JpegBitReader::receive_extend` and replaced unchecked `pos + 2` and `pos + seg_len` additions in `decode_jpeg` with `checked_add`.
- Exposed `decode_jpeg` as `pub` for direct integration fuzzing.

### RIFF / AVI Container Demuxer (`crates/al-hle/src/mfplat_avi.rs`)
- Stopped a quadratic `O(movi_lists * idx1_entries)` CPU amplification attack in `parse_avi` / `parse_idx1_keyframes` (where thousands of empty `LIST movi` chunks multiplied every `idx1` lookup) by capping `MAX_AVI_MOVI_LISTS = 64`.
- Saturated `u128 -> u64` video/audio duration calculations and `u128 -> i64` sample timestamps and durations so extreme `scale`, `rate`, or `total_frames` headers never silently wrap.

### Compressed WAV (G.711 and MS/IMA ADPCM) Decoder (`crates/al-hle/src/mfplat_adpcm.rs`)
- Fixed `ParsedCompressedWav::read_decoded_chunk` failing with `MF_E_INVALIDMEDIATYPE` on valid `fact`-trimmed MS-ADPCM streams where the final block has exactly 1 remaining frame (`fact_samples % samples_per_block == 1`): decode `target_frames.max(2)` and truncate to `target_frames * ch`.
- Hardened `ParsedCompressedWav::parse_chunks` to reject `data.len() > MF_MAX_BUFFER_BYTES` before copying `data.to_vec()`, and clamped `samples_per_block` for both MS-ADPCM and IMA-ADPCM to the physical maximum frames that `block_align` bytes can hold.
- Added zero-divisor and multiplication-overflow guards (`sample_rate == 0`, `channels == 0`, `samples_per_block == 0`, `cursor.checked_mul(*samples_per_block)`) across `seek_cursor`, `sample_timestamp_100ns`, and `read_decoded_chunk`, and checked cumulative `out.len() + total_samples` against `MF_MAX_BUFFER_BYTES` in `decode_ms_adpcm_block` and `decode_ima_adpcm_block`.

### Sandboxed Virtual Filesystem (`crates/al-hle/src/vfs.rs`)
- Hardened `resolve_guest_path` and `normalize_mount_prefix` to explicitly reject NT object-manager and device prefixes (`\?\`, `\??\`, `/?/`, `/??/`, `\Device\`, `\DosDevices\`, `\Global??\`) and ADS colons in mount prefixes, and expanded `is_reserved_win32_device_name` to block `CONIN$` and `CONOUT$`.
- Hardened `split_guest_dir_and_pattern` to enforce `MAX_VFS_PATH_LEN` and reject `..`, dot-only, and colon/ADS patterns in the trailing wildcard component.
- Stopped an OOM allocation bug in `read_file` and `read_file_at` when called with huge `max_bytes` (such as `usize::MAX`) by capping buffer allocation to the remaining file size and `MAX_VFS_READ_BYTES` (256 MiB).
- Replaced `saturating_add` with `checked_add` for `entry_end` in `pack_dir_info_entries`.

## New Tests

- `crates/al-hle/tests/entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening.rs`:
  - `regression_bcrypt_oid_base128_overflow_and_dpapi_description_cap`
  - `regression_tiff_lzw_full_table_and_tile_amplification_bomb`
  - `regression_jpeg_baseline_16bit_dqt_dc_overflow_no_panic`
  - `regression_avi_excessive_movi_lists_and_duration_saturation`
  - `regression_adpcm_fact_single_tail_frame_and_mutated_fields_no_panic`
  - `regression_vfs_nt_namespace_console_devices_wildcard_and_huge_read`
  - `fuzz_1000_bcrypt_crypt32_der_x509_dpapi_and_blobs` (1,000 deterministic cases)
  - `fuzz_1000_wic_ico_tiff_and_jpeg_decoders` (1,000 deterministic cases)
  - `fuzz_1000_mfplat_avi_and_adpcm_parsers_and_decoders` (1,000 deterministic cases)
  - `fuzz_1000_vfs_path_normalization_sandbox_and_dir_packing` (1,000 deterministic cases)

## Files Changed

- `crates/al-hle/src/bcrypt_crypt32.rs`
- `crates/al-hle/src/wic_ico_tiff.rs`
- `crates/al-hle/src/wic_jpeg.rs`
- `crates/al-hle/src/mfplat_avi.rs`
- `crates/al-hle/src/mfplat_adpcm.rs`
- `crates/al-hle/src/vfs.rs`
- `crates/al-hle/tests/entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening.rs`
- `docs/devlog/entries/0786_m13_harden_bcrypt_wic_avi_adpcm_vfs_fuzz.md`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening -j 2 -- --nocapture`: PASS (10 passed, 0 failed in 0.07s).
  - `cargo test -p al-hle -j 2 --lib bcrypt_crypt32`: PASS (5 passed, 0 failed in 0.09s).
  - `cargo test -p al-hle -j 2 --lib wic_`: PASS (37 passed, 0 failed in 0.02s).
  - `cargo test -p al-hle -j 2 --lib mfplat_avi`: PASS (4 passed, 0 failed in 0.01s).
  - `cargo test -p al-hle -j 2 --lib mfplat_adpcm`: PASS (6 passed, 0 failed in 0.01s).
  - `cargo test -p al-hle -j 2 --lib vfs::`: PASS (7 passed, 0 failed in 0.01s).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-786`: PASS (1,567 files scanned).
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-786`: PASS.
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening -j 2 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry786_bcrypt_wic_avi_adpcm_vfs_fuzz_hardening -j 2 -- --nocapture`: PASS (10 passed, 0 failed in 0.09s).
  - `cargo test -p al-hle -j 2 --lib bcrypt_crypt32`: PASS (5 passed, 0 failed in 0.11s).
  - `cargo test -p al-hle -j 2 --lib wic_`: PASS (37 passed, 0 failed in 0.09s).
  - `cargo test -p al-hle -j 2 --lib mfplat_avi`: PASS (4 passed, 0 failed in 0.05s).
  - `cargo test -p al-hle -j 2 --lib mfplat_adpcm`: PASS (6 passed, 0 failed in 0.08s).
  - `cargo test -p al-hle -j 2 --lib vfs::`: PASS (7 passed, 0 failed in 0.04s).
