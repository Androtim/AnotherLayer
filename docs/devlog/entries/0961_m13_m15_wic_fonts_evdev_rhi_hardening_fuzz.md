# Entry #961: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for WIC/DirectWrite/evdev + RHI CPU-Side Translation/Allocator/WSI

**Date:** 2027-01-01
**Branch:** `feat/entry961-m13-m15-wic-dwrite-evdev-rhi-cmd-fuzz`
**Milestone:** M13/M15 (Deep hardening of bounds, integer-overflow, and unchecked-unwrap paths across `al-hle` WIC/DirectWrite/evdev modules and `al-rhi` CPU-side command translation, allocator, async compute, root spilling, X11 pointer, and WSI presenter modules, paired with 2,400 deterministic adversarial fuzz cases executing on explicit 1 MiB worker thread stacks with `RUST_MIN_STACK` unset)

## Summary

1. **Real Bugs Fixed in `crates/al-hle/src/wic_com.rs` (WIC Imaging):**
   - **Missing source-buffer length validation in `WicBuffer::convert`:** `WicBuffer::convert` previously validated destination dimensions and iterated `src_pixels.chunks_exact(src_bpp)` without validating `src_pixels.len() >= expected_src` or clamping to `&src_pixels[..expected_src]`. A truncated or oversized source pixel buffer could silently emit a short or oversized output buffer violating dimension invariants. Added `validate_image_dims(width, height, src_bpp)?`, rejected short buffers with `WINCODEC_ERR_BADIMAGE`, and sliced `&raw_src_pixels[..expected_src]`.
   - **Unchecked stride multiplication in `DecodedImage` and `ExtImage`:** Hardened `DecodedImage::stride` with `saturating_mul`, replaced `ExtImage::stride` with `checked_stride`, and checked `width * bpp` via `checked_mul` in both `DecodedImage::copy_pixels` and `ExtImage::copy_pixels` so overflowing dimensions return `WINCODEC_ERR_BADIMAGE` instead of panicking.

2. **Real Bugs Fixed in `crates/al-rhi/src/` (Command Translation, Async Compute, Root Spilling):**
   - **Unchecked `usize` index-slice addition (`crates/al-rhi/src/cmd_translate.rs`):** Replaced `start + (*index_count as usize)` in `execute_translated_guest_command_list` with `start.checked_add(*index_count as usize)`, returning `AlError::invalid_input` on overflow.
   - **Unchecked `.unwrap()` and multiply in framebuffer readback sizing (`crates/al-rhi/src/async_compute.rs`):** Replaced two non-test `usize::try_from(...).unwrap() * ... * 4` expressions in `AsyncComputeEnduranceEngine::finish_and_verify` with `checked_mul` returning `AlError::invalid_input` on overflow.
   - **Unchecked ring-cursor and counter arithmetic (`crates/al-rhi/src/root_spill.rs`):** Replaced `self.write_cursor + aligned_bytes` with `checked_add` and switched monotonic allocation/spill/wraparound telemetry counters in `RootSpillRing::allocate_and_stage` to `saturating_add`.

3. **Audited Modules (Zero Panics Found Under Adversarial Stress):**
   - Audited `wic_encode.rs`, `wic_gif.rs`, `wic_ico_tiff.rs`, `wic_jpeg.rs`, `wic_webp.rs`, `wic_webp_vp8.rs`, `dwrite_com.rs`, `dwrite_glyph.rs`, `evdev.rs`, `evdev_device.rs`, `evdev_map.rs`, `input.rs`, `input_win32.rs`, `allocator.rs`, `x11_pointer.rs`, `wsi_presenter.rs`, and `wsi_presenter/keyboard.rs`.

4. **Deterministic 1 MiB Stack Fuzzing Suites:**
   - `crates/al-hle/tests/entry961_wic_fonts_evdev_fuzz.rs`: 1,200 deterministic malformed/adversarial inputs on an explicit 1 MiB worker thread stack covering WIC PNG/BMP/TGA/JPEG/WebP/GIF/ICO/TIFF decoders, `DecodedImage` convert/scale/clip/flip-rotate/copy/encode transforms, DirectWrite SFNT/TTC/cmap/hmtx/glyf/loca font parsing, and evdev input-event/stream/sysfs-bitmap/axis-range/XInput controller paths.
   - `crates/al-rhi/tests/entry961_cmd_allocator_wsi_fuzz.rs`: 1,200 deterministic malformed/adversarial inputs on an explicit 1 MiB worker thread stack covering `GuestCommandList` validation/lowering, indirect draw/compute pre-clamping, PM4 stream decoding, `SmallTexturePool` + `GpuResourceAllocator` + adaptive VRAM budget + DMA guards, `select_async_compute_queue` + `TimelineDependencyTracker`, `RootSpillRing`, X11/XCB 32-byte pointer wire decoding, and `MouseState` + keyboard scan/VK mapping.

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`, `unset RUST_MIN_STACK`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-rhi --lib -j 3`: PASS (365 passed, 0 failed, 1 ignored).
  - `cargo test -p al-rhi --test entry961_cmd_allocator_wsi_fuzz -j 3`: PASS (1 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo test -p al-hle --test entry961_wic_fonts_evdev_fuzz -j 3`: PASS (1 passed, 0 failed; 1,200 deterministic fuzz cases on 1 MiB stack).
  - `cargo test -p al-hle --lib wic_com -j 3`: PASS (22 passed, 0 failed).
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
