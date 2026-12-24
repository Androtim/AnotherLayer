# Entry #819: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `resolver`, `spatial_audio`, `video_bridge`, `evdev_poll`, `xg_layout`, and `pso_library`

**Date:** 2026-12-24
**Branch:** `entry819-m13-harden-resolver-spatial-video-evdev-xglayout-pso-fuzz`
**Milestone:** M13 (defensive security and stability hardening across PE import resolution, 3D spatial audio, Bink2/BT.709 video bridge, Linux evdev polling, XG texture layout/swizzling, and D3D12 PSO cache serialization, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

24 bugs fixed across 6 modules:

1. **`crates/al-hle/src/resolver.rs` (4 bugs fixed):**
   - Replaced unchecked addition in `ImportAuditReport::covered_ratio` with saturating sums clamped to `0.0..=1.0`.
   - Rejected ordinal `0`, NUL-containing strings, and oversized DLL/symbol names (`MAX_DLL_NAME_LEN = 512`, `MAX_SYMBOL_NAME_LEN = 4,096`) before heap allocation in `resolve_ordinal_symbol` and `classify_import`.
   - Enforced strict unsigned ASCII-digit ordinal parsing in `resolve_import_symbol_name` so signed tokens like `#+1` are no longer accepted as ordinals.
   - Bounded `audit_imports` at `MAX_AUDIT_DLLS` (4,096), `MAX_AUDIT_SYMBOLS_PER_DLL` (65,536), and `MAX_UNSUPPORTED_SYMBOLS_PER_DLL` (1,024), using saturating counters and UTF-8 char-boundary truncation.

2. **`crates/al-hle/src/spatial_audio.rs` (6 bugs fixed):**
   - Fixed a `f32::clamp(min, max)` panic in `evaluate_spatial_params` when `ref_distance > 100.0` and `max_distance` was `NaN`/`Inf` (fallback now enforces `max_d >= ref_d`).
   - Computed 3D emitter-to-listener distance and direction in `f64` so large finite `f32` coordinates (such as `1e30`) cannot overflow `dot3` into `Inf`/`NaN`.
   - Sanitized all `NaN`/`Inf` inputs across `set_listener` (including `speed_of_sound_mps` clamped to `50.0..=10,000.0`), `CombFilter`, `AllpassFilter`, `SchroederReverbBus`, `read_itd_delayed`, and `sample_cubic_catmull_rom` (preventing integer index overflow on extreme cursor positions).
   - Clamped `mix_frames` `frame_count` to `MAX_SPATIAL_MIX_QUANTUM_FRAMES` (65,536) to prevent `frame_count * 2` overflow and OOM allocations.
   - Enforced `MAX_SPATIAL_EMITTERS` (256), `MAX_EMITTER_PCM_SAMPLES` (2,880,000 = 60s mono at 48 kHz), `MAX_EMITTER_GAIN` (1,024.0), and wraparound-safe non-zero handle allocation.
   - Clamped `AudioSink::write_stereo_f32` accepted frame counts in `pump_to_sink` before `VecDeque::drain` and bounded `pending_sink_samples` at 262,144 stereo frames.

3. **`crates/al-hle/src/video_bridge.rs` (5 bugs fixed):**
   - Added `MAX_VIDEO_DIM` (8,192) and `MAX_VIDEO_RGBA_BYTES` (160 MiB) bounds with checked arithmetic across `validate_420_dimensions`, `decode_nv12_bt709_to_rgba8`, `decode_yuv420p_bt709_to_rgba8`, and `encode_rgba8_to_nv12_bt709`, replacing saturating stride math with checked multiplication.
   - Fixed `u64` overflow panic in `get_frame_buffers_info` for huge dimensions using checked multiplication and addition.
   - Enforced `MAX_BINK_SESSIONS` (128), `MAX_QUEUED_VIDEO_FRAMES` (64), `MAX_BINK_ASYNC_THREADS` (16), `MAX_BINK_LABEL_BYTES` (256), and non-zero `fps_den` in `open_with_options`.
   - Fixed `VideoBridgeRuntime::default()` starting at null handle `BinkHandle(0)` by implementing `Default` via `Self::new()`.
   - Guarded SHA-256 prefix slicing in `enqueue_decoded_frame` with `.get(..16)`.

4. **`crates/al-hle/src/evdev_poll.rs` (3 bugs fixed):**
   - Capped `Reports::consume` at `MAX_EVDEV_POLL_BATCH_EVENTS` (4,096) per poll batch, entering `dropped = true` on truncation so the next `SYN_REPORT` resynchronizes from a clean device snapshot, and exposed cross-platform `EvdevReportAccumulator`.
   - Removed unchecked `.unwrap()` panic in non-Linux `Owner::publish` and guarded `index >= XINPUT_MAX_SLOTS`.
   - Capped `EvdevPoller::refresh` discovered device iteration and `failures` tracking at `MAX_EVDEV_DISCOVERED_DEVICES` (64) and used `Instant::checked_add`.

5. **`crates/al-hle/src/xg_layout.rs` (3 bugs fixed):**
   - Replaced saturating pitch, slice, offset, array, and total-size arithmetic in `compute_texture_layout` with checked math (`checked_mul`, `checked_add`, `checked_align_up`) so extreme 2D/3D dimensions return `Err` instead of producing corrupted overlapping mip offsets.
   - Fixed `xg_swizzle_copy` output sizing (`tiled_len.max(tiled_capacity)` instead of `.min(tiled_len)`) so small wide high-bpp textures (such as `9x1 R32G32B32A32Float`) no longer drop trailing texels on tile/untile round-trip, and hardened all tile/linear byte offsets with checked math.
   - Fixed `XgLayoutRuntime::default()` starting at null handle `XgComputerHandle(0)` and enforced `MAX_XG_COMPUTERS` (4,096) with wraparound-safe handle allocation.

6. **`crates/al-hle/src/pso_library.rs` (3 bugs fixed):**
   - Enforced strict deserialization caps: `MAX_PSO_BLOB_BYTES` (64 MiB), `MAX_PSO_STRING_BYTES` (4,096), `MAX_SPIRV_WORDS` (1,048,576), `MAX_PSO_BINDINGS` (4,096), `MAX_PSO_VS_INPUTS` (256), `MAX_PSO_INPUT_ELEMENTS` (256), and `MAX_PIPELINE_LIBRARY_ENTRIES` (16,384).
   - Rejected non-finite `slope_scaled_depth_bias` (`NaN`/`Inf`) during `decode_payload_body` even when the SHA-256 envelope is valid.
   - Hardened `encode_pipeline_library` and `compute_pso_desc_hash` pre-allocation capacity calculations with saturating arithmetic.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 9 integration tests (5 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry819_resolver_spatial_video_evdev_xglayout_pso_fuzz_hardening.rs`:

- `entry819_resolver_bounds_ordinal_strictness_and_report_saturation`
- `entry819_pso_library_caps_non_finite_bias_and_oversized_counts`
- `entry819_spatial_audio_nan_clamp_panic_emitter_caps_and_sink_bounds`
- `entry819_video_bridge_and_xg_layout_overflow_caps_and_swizzle_parity`
- `entry819_evdev_poll_batch_cap_dropped_recovery_and_axis_bounds`
- `entry819_fuzz_1000_resolver_and_pso_library` (1,000/1,000 ok)
- `entry819_fuzz_1000_spatial_audio` (1,000/1,000 ok)
- `entry819_fuzz_1000_video_bridge_and_xg_layout` (1,000/1,000 ok)
- `entry819_fuzz_1000_evdev_poll` (1,000/1,000 ok)

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry819_resolver_spatial_video_evdev_xglayout_pso_fuzz_hardening --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry819_resolver_spatial_video_evdev_xglayout_pso_fuzz_hardening -j 4 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-hle --lib -j 4 -- resolver spatial_audio video_bridge evdev_poll xg_layout pso_library`: PASS (42/42).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry819_resolver_spatial_video_evdev_xglayout_pso_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry819_resolver_spatial_video_evdev_xglayout_pso_fuzz_hardening -j 2 -- --nocapture`: PASS (9/9).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-819`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-819`: PASS.
