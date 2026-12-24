# Entry #836: M13 Deep Security/Stability Hardening & 4x 1,000-Case Fuzz Harnesses for `al-core`, `evdev`, `input_win32`, and `audio_alsa`

**Date:** 2026-12-24
**Branch:** `entry836-m13-harden-core-evdev-inputwin32-alsa-bench-fuzz`
**Milestone:** M13 (deep security and stability hardening across `al-core` and `al-hle` input/evdev/ALSA modules, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Hardening fixes landed across all 9 targeted modules:

1. **`crates/al-core/src/hash.rs`:**
   - Replaced the full-input `Vec` copy (`padded`) in `sha256` with zero-allocation streaming over `data.chunks_exact(64)` plus a fixed 128-byte stack tail buffer, eliminating unbounded heap copies on large inputs.
   - Added FIPS 180-4 known-vector and block-boundary unit tests (`55`, `56`, `63`, `64`, `65`, `127`, `128`, `129` bytes).

2. **`crates/al-core/src/crash_report.rs` and `crates/al-core/src/lib.rs`:**
   - Added explicit hard caps (`MAX_CRASH_BUNDLE_EVENTS = 1024`, `MAX_CRASH_BUNDLE_SHADERS = 256`, `MAX_CRASH_EVENT_FIELDS = 64`, `MAX_CRASH_TEXT_BYTES = 4096`, `MAX_CRASH_LABEL_BYTES = 256`) and re-exported them from `al-core`.
   - Sanitized `crate_version`, `target_os`, and `target_arch` in `CrashDiagnosticBundleBuilder::build` instead of cloning them raw from provenance.
   - Bounded `sanitize_crash_text` and `sanitize_path_or_label` at safe UTF-8 char boundaries, stripped ASCII control characters while preserving the `"unnamed"` fallback for empty/control-only labels, and extended `escape_json` to escape `\x7f`, `\u{2028}`, and `\u{2029}`.

3. **`crates/al-hle/src/evdev.rs`:**
   - Added `MAX_INPUT_EVENTS_PER_PARSE` (65,536) in `parse_input_events` to bound single-call allocations.
   - Changed `EvdevGamepadTracker::apply` report counter increment to `saturating_add(1)`.

4. **`crates/al-hle/src/evdev_device.rs`:**
   - Added `MAX_CAPABILITY_BITMAP_WORDS` (1,024) and strict ASCII hex validation in `parse_capability_bitmap` (rejecting signed tokens such as `"+1"`).
   - Replaced `EvdevStreamDecoder`'s heap `Vec<u8>` buffer with a fixed 24-byte stack array so partial-record framing uses zero heap memory and can never balloon in capacity.
   - Bounded sysfs reads in `discover_gamepads_in` to 16 KiB per file and capped discovered devices at `MAX_DISCOVERED_GAMEPADS` (256).

5. **`crates/al-hle/src/evdev_map.rs`:**
   - Upgraded `AxisRange::scale_unsigned` to `i128` arithmetic with explicit `out_max <= 0` and `span <= 0` guards, preventing overflow across the full `i32::MIN..=i32::MAX` domain.
   - Exposed `AxisRange::is_valid`, `AxisRange::map_stick`, and `AxisRange::map_trigger` helpers.

6. **`crates/al-hle/src/evdev_output.rs`:**
   - Replaced unchecked `self.slots[index]` indexing with `.get(index)` / `.get_mut(index)` in `State::accepts`, `Output::bind`, `Output::unbind`, and `Output::request` so out-of-range slot indices never panic.
   - Switched `Slot::cancel` (`stop`) and `Output::bind` (`generation`) counters to `saturating_add(1)` and added Linux unit test `bounds_tests::out_of_range_slot_indices_never_panic`.

7. **`crates/al-hle/src/input_win32.rs`:**
   - Guarded `user_index >= XINPUT_MAX_SLOTS` in `LoadedXInputDll::read_slot`, `write_rumble`, and `Win32XInputPoller::forward_rumble`.
   - Updated `Win32XInputPoller::poll_with_ops` (now `pub` for deterministic testing) to only cache rumble state and increment `rumble_updates` when `write_rumble` returns `ERROR_SUCCESS`, preventing failed writes from poisoning the cache.

8. **`crates/al-hle/src/audio_alsa.rs`:**
   - Guarded against null `pcm` handles in `AlsaAudioSink::try_open_default`.
   - Added `MAX_ALSA_WRITE_FRAMES` (65,536) and extracted pure testable helpers `sanitize_stereo_f32_chunk` and `execute_alsa_write_with`: rejects odd sample counts, clamps non-finite/`-0.0`/out-of-range samples, caps per-call frame count, clamps bogus driver return values `rc > frames`, and clamps negative `c_long` errors to `c_int::MIN..=c_int::MAX` before `snd_pcm_recover`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 8 integration tests (4 targeted regression suites + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics) in `crates/al-hle/tests/entry836_core_evdev_inputwin32_alsa_fuzz_hardening.rs`:

- `regression_al_core_crash_report_and_hash_hardening`
- `regression_evdev_parsing_bitmaps_calibration_and_mapping`
- `regression_input_win32_poller_rumble_and_slot_bounds`
- `regression_audio_alsa_and_sink_hardening`
- `fuzz_1000_al_core_crash_report_and_hash` (1,000/1,000 ok)
- `fuzz_1000_evdev_bitmaps_stream_and_mapping` (1,000/1,000 ok)
- `fuzz_1000_input_win32_poller_and_rumble` (1,000/1,000 ok)
- `fuzz_1000_audio_alsa_and_stereo_sink` (1,000/1,000 ok)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-core --all-targets -j 4 -- -D warnings`: PASS.
  - `cargo clippy -p al-hle --test entry836_core_evdev_inputwin32_alsa_fuzz_hardening --lib -j 4 -- -D warnings`: PASS.
  - `cargo test -p al-core -j 4`: PASS (34/34).
  - `cargo test -p al-hle --test entry836_core_evdev_inputwin32_alsa_fuzz_hardening -j 4 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-hle --lib -j 4 -- evdev input_win32`: PASS (22/22).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-core --all-targets -j 2 -- -D warnings`: PASS.
  - `cargo clippy -p al-hle --test entry836_core_evdev_inputwin32_alsa_fuzz_hardening --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-core -j 2`: PASS (34/34).
  - `cargo test -p al-hle --test entry836_core_evdev_inputwin32_alsa_fuzz_hardening -j 2 -- --nocapture`: PASS (8/8).
  - `cargo test -p al-hle --lib -j 2 -- evdev_output audio_alsa`: PASS (14/14).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-836`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-836`: PASS.
