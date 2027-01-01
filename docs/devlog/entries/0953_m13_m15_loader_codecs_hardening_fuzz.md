# Entry #953: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-loader` and `al-hle` Codecs/Media

**Date:** 2027-01-01
**Branch:** `feat/entry953-m13-m15-loader-codecs-hardening-fuzz`
**Milestone:** M13/M15 (Hardening real 1 MiB stack-overflow, integer-overflow, and quantization clamping bugs across `al-loader` and pure-Rust `al-hle` media/codec parsers & decoders, paired with 2,400 deterministic adversarial fuzz cases executing on explicit 1 MiB worker thread stacks with `RUST_MIN_STACK` unset)

## Summary

1. **Real Bugs Fixed in `crates/al-hle/src/` (Pure-Rust Codecs & Media):**
   - **AV1 decoder 1 MiB stack overflow (`mfplat_av1_inter.rs`, `mfplat_av1.rs`):** `RefFrameStore` previously stored `[Option<RefFrameSlot>; 8]` inline by value, with each `RefFrameSlot` embedding `Av1Cdfs` inline. Creating and returning `Av1Decoder` through `parse_av1_input_media_type` and `mf_mft_set_input_type_impl` overflowed a 1 MiB worker thread stack with `SIGSEGV` in debug builds (confirmed via `gdb` backtrace). Boxed `RefFrameStore::slots` as `[Option<Box<RefFrameSlot>>; NUM_REF_FRAMES]` and updated `Av1Decoder::update_reference_frames` to box slots once per frame, shrinking `Av1Decoder` from >300 KiB inline to ~160 bytes and eliminating the 1 MiB stack overflow.
   - **AV1 warped-motion shear parameter integer overflows (`mfplat_av1_inter.rs`):** `setup_shear` performed unchecked `i32` subtractions (`warp_params[2] - (1 << WARPEDMODEL_PREC_BITS)` and `warp_params[5] - ...`) and an unchecked `i64` product `w * i64::from(div_factor)` where `w = warp_params[3] * warp_params[4]` can exceed `i64::MAX / 4096`. Promoted intermediate products to `i128` via `round2_signed_i128`, switched subtractions to `i64` / `saturating_sub` before clamping to `i16::MIN..=i16::MAX`, and added unit test `entry953_setup_shear_extreme_warp_params_no_overflow`.
   - **AV1 transform block `cul_level` `i32` overflow (`mfplat_av1.rs`):** In 32x32 transform blocks (1,024 coefficients), accumulating Golomb-extended levels (up to ~2.1M each) with unchecked `cul_level += level` could overflow `i32` before clamping to 63. Replaced with `cul_level = cul_level.saturating_add(level)`.
   - **H.264 inverse transform `qp_prime` clamping (`mfplat_h264.rs`):** `dequant_idct4x4_add` and `dequant_idct8x8_add_bd` did not clamp `qp_prime` to `0..=87` (unlike `inv_hadamard_4x4_scale`), leaving shift offsets `3 - qp_div6` / `5 - qp_div6` unguarded against negative inputs. Added `qp_prime.clamp(0, 87)` to both functions.
   - **AAC-LC window table stack frame reduction (`mfplat_aac.rs`):** `AacWindows` previously initialized two `[f64; 2048]` and two `[f64; 256]` arrays inline on the stack inside `aac_windows()` (~108 KiB of stack frame on first call in debug builds). Switched `AacWindows` fields to heap-backed `Vec<f64>` inside the `OnceLock`.

2. **Audit of `crates/al-loader/src/`:**
   - Audited `delay_imports.rs`, `delay_import.rs`, `load_config.rs`, `resources.rs`, `resource_decoders.rs`, `tls.rs`, `pdata_isa.rs`, `debug_exports.rs`, and `reloc.rs` for unchecked arithmetic, shift overflow, out-of-bounds indexing, recursion depth, and stack-frame safety. All bounds checks, cycle guards, and caps held cleanly under 1,200 adversarial inputs on an explicit 1 MiB stack.

3. **Deterministic 1 MiB Stack Fuzzing Suites:**
   - `crates/al-loader/tests/entry953_loader_hardening_fuzz.rs`: 1,200 deterministic malformed/truncated/boundary inputs on an explicit 1 MiB worker thread stack covering `delay_imports`, `delay_import`, `load_config`, `resources`, `resource_decoders`, `tls`, `pdata_isa`, `debug_exports`, and `reloc`.
   - `crates/al-hle/tests/entry953_codecs_media_hardening_fuzz.rs`: 1,200 deterministic malformed/truncated/boundary inputs on an explicit 1 MiB worker thread stack covering H.264, HEVC, VP9, AV1, Opus (via MFT and direct decoders), MP4/Y4M demux, WebM/Matroska EBML, AAC-LC, MP3, Vorbis, Ogg/FLAC, AVI, ADPCM, and Video Color conversion.

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-loader --lib -j 3`: PASS (73 passed, 0 failed, 0 ignored).
  - `cargo test -p al-loader --test entry953_loader_hardening_fuzz -j 3`: PASS (1 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo test -p al-hle --test entry953_codecs_media_hardening_fuzz -j 3`: PASS (1 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo test -p al-hle --lib entry953_setup_shear_extreme_warp_params_no_overflow -j 3`: PASS (1 passed, 0 failed).
  - `cargo run -p xtask -j 3 -- policy`: PASS (2,364 files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS (48 progress/trace files validated).
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
