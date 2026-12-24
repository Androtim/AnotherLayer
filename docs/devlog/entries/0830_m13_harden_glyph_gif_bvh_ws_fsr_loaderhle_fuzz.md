# Entry #830: M13 Deep Security/Stability Hardening & 4x 1,000-Case Fuzz Harnesses for `dwrite_glyph`, `wic_gif`, `wic_encode`, `bvh_builder`, `websocket`, `fidelityfx`, and `loader_hle`

**Date:** 2026-12-24
**Branch:** `entry830-m13-harden-glyph-gif-bvh-ws-fsr-loaderhle-fuzz`
**Milestone:** M13 (deep security and stability hardening across 7 `al-hle` runtime/parser modules, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Hardening fixes landed across all 7 targeted `al-hle` modules:

1. **`crates/al-hle/src/dwrite_glyph.rs`:**
   - Added `MAX_COMPOUND_EXPANSIONS` (256) and tracked `components_visited` in `ParseBudget` inside `parse_glyf_recursive` to stop exponential DAG/diamond compound-glyph recursion bombs (even with empty leaf glyphs).
   - Rejected duplicate/non-increasing `endPtsOfContours` (`ep <= pe`) early in `parse_simple_glyph`, and validated finiteness of composed transforms and transformed points.
   - Hardened `flatten_quad_bezier` against non-finite inputs and `dx * dx + dy * dy` overflow to `Inf`.
   - Enforced `MAX_GLYPH_CONTOURS` and `MAX_RASTER_EDGES` (131,072) in `rasterize_outline_matrix`, switched `y_base` to `i64` arithmetic, used saturating winding addition, filtered non-finite edge crossings, and prevented `u32 as i32` negative wrap in `composite_glyph_bitmaps`.

2. **`crates/al-hle/src/wic_gif.rs`:**
   - Added per-frame RGBA pixel budget (`expected_pixels * 4 <= WIC_MAX_DECODED_BYTES`) and cumulative `cumulative_lzw_pixels` cap across frames to block multi-frame off-canvas LZW expansion bombs on tiny canvases.
   - Added checked coordinate addition and early `break` on out-of-canvas compositing/disposal loops, handled `expected_pixels == 0` cleanly in `decompress_lzw`, and exposed `decode_gif` as `pub`.

3. **`crates/al-hle/src/wic_encode.rs`:**
   - Validated input image dimensions and pixel buffer length before format conversion in `encode_bmp` and `encode_png`.
   - Replaced unchecked capacity arithmetic in `encode_zlib_stored` and `encode_png` with checked arithmetic returning `E_OUTOFMEMORY`, and exposed `encode_bmp`, `encode_png`, and `encode_image_bytes` as `pub`.

4. **`crates/al-hle/src/bvh_builder.rs`:**
   - Fixed a real debug-mode `u64` overflow panic in `copy_acceleration_structure` (`BvhCopyMode::Compact`) by computing `(size * 3) / 4` in `u128`.
   - Fixed `BvhBuilderRuntime::default()` so `next_id` starts at `1` (matching `new()`) instead of issuing null handle `0`, and used `checked_add` on handle allocation and `saturating_add` on counters and serialized size alignment.
   - Added `MAX_BVH_BUILDERS` (4,096), `MAX_TRACKED_AS_PER_BUILDER` (65,536), and `MAX_BVH_BATCH_SIZE` (16,384), rejected unalignable `sz > u64::MAX - 255` in `rehydrate_batched_2x`, and made `build_batched_2x` and `rehydrate_batched_2x` atomic on partial-batch errors.

5. **`crates/al-hle/src/websocket.rs`:**
   - Added `MAX_HANDSHAKE_HEADERS` (256) and `MAX_HANDSHAKE_HEADER_BYTES` (8,192) limits and rejected empty/CR/LF/NUL `Sec-WebSocket-Key` values in `validate_upgrade`.
   - Added an explicit `tail_len` bounds guard in `Message::validate` and released `Decoder.payload` memory when decoding ends on `Err` or `Close`.

6. **`crates/al-hle/src/fidelityfx.rs`:**
   - Fixed `FfxRuntime::default()` to start `next_id` at `1` instead of `0`, and added `MAX_FFX_CONTEXTS` (256), `MAX_FFX_DIM` (32,768), and `MAX_JITTER_PHASE_COUNT` (1,024).
   - Validated finite `jitter_x`, `jitter_y`, `frame_time_delta_ms` (`>= 0.0`), and `sharpness` (`0.0..=1.0`) in `dispatch`, used `f64` math with clamping in `GetRenderResolutionFromQualityMode` and `GetJitterPhaseCount`, and used `i64` arithmetic in `GetJitterOffset` / `halton`.

7. **`crates/al-hle/src/loader_hle.rs`:**
   - Added `MAX_REGISTERED_MODULES` (1,024), `MAX_EXPORTS_PER_MODULE` (8,192), `MAX_MODULE_NAME_BYTES` (512), `MAX_SYMBOL_NAME_BYTES` (512), and `MAX_MODULE_PATH_BYTES` (4,096).
   - Rejected empty, NUL-embedded, or overlong module names, symbol names, and paths across all registry and lookup entrypoints, ignored `image_base == 0` in `register_guest_image`, and enforced module and export caps.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 8 integration tests (4 targeted regression suites + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics) in `crates/al-hle/tests/entry830_glyph_gif_bvh_ws_fsr_loaderhle_fuzz_hardening.rs`:

- `regression_dwrite_glyph_compound_dag_bomb_and_edge_cases`
- `regression_wic_gif_and_encode_hardening`
- `regression_bvh_builder_overflow_and_bounds_hardening`
- `regression_websocket_fidelityfx_loader_hle_hardening`
- `fuzz_1000_dwrite_glyph` (1,000/1,000 ok)
- `fuzz_1000_wic_gif_and_encode` (1,000/1,000 ok)
- `fuzz_1000_bvh_builder` (1,000/1,000 ok)
- `fuzz_1000_websocket_fidelityfx_loader_hle` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry830_glyph_gif_bvh_ws_fsr_loaderhle_fuzz_hardening --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry830_glyph_gif_bvh_ws_fsr_loaderhle_fuzz_hardening -j 4 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-hle --lib -j 4 -- dwrite_com:: wic_gif:: bvh_builder:: websocket:: fidelityfx:: loader_hle::`: PASS (47/47).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry830_glyph_gif_bvh_ws_fsr_loaderhle_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry830_glyph_gif_bvh_ws_fsr_loaderhle_fuzz_hardening -j 2 -- --nocapture`: PASS (8/8).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-830`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-830`: PASS.
