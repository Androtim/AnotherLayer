# Entry #877: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` Audio/DirectWrite/COM and `al-runtime` Execution/Path/Diagnostics Surfaces

**Date:** 2027-01-01
**Branch:** `entry877-m13-m15-hle-runtime-audio-com-deep-hardening-fuzz`
**Milestone:** M13 / M15 (deep defensive hardening across `al-hle` audio, DirectWrite, and D3D11/D3D12 COM boundaries plus `al-runtime` CLI arguments, guest path translation, SEH unwind, and diagnostics serialization, backed by 7 targeted regression tests and 4x 1,000-case 1 MiB stack fuzz harnesses)

## Summary

Audited and hardened 8 modules across `al-hle` and `al-runtime` covering untrusted input, arithmetic overflow, OOM bomb, and guest-ABI boundary surfaces not previously addressed by Entries #848, #850, #854, #863, and #871:

1. **`crates/al-hle/src/audio_wasapi.rs` (5 bugs fixed):**
   - Clamped `CaptureAudioSink::new` `capacity_frames` to `[1, MAX_CAPTURE_SINK_FRAMES]` (`262_144`) using saturating multiplication so extreme values such as `usize::MAX` cannot overflow or trigger an OOM panic.
   - Validated channel count (`1..=8`) and sample rate (`100..=384_000 Hz`) in `mix_to_stereo_48k`, capped resampled output frames at `MAX_RESAMPLED_STEREO_FRAMES` (`1_048_576`) with saturating `u64` arithmetic, and clamped finite input amplitudes to `[-1e6, 1e6]` so multichannel downmix sums and linear resampling cannot overflow `f32::MAX` to `Inf` or `NaN` (caught directly by the new audio fuzzer).
   - Capped silent-buffer expansion in `guest_wasapi::rc_release_buffer` (`AUDCLNT_BUFFERFLAGS_SILENT`) to `MAX_BUFFER_FRAMES` so low-sample-rate silent submissions cannot allocate hundreds of megabytes before ring clamping.
   - Enforced `MAX_WAVEOUT_BUFFER_BYTES` (16 MiB) in `winmm_waveout::wave_out_write` (returning `MMSYSERR_INVALPARAM` on oversized headers) and bounded `WaveOutQueue::stereo_48k` to `MAX_WAVEOUT_QUEUE_SAMPLES` (`192_000 * 2`).

2. **`crates/al-hle/src/xaudio2_com.rs` (3 bugs fixed):**
   - Rejected `loop_end <= play_begin` in `src_submit_source_buffer` (`XAUDIO2_E_INVALID_CALL`), preventing zero-frame overshoot and spurious `LoopEnd` callbacks on inverted loop/play ranges.
   - Added hard upper bounds on `EngineState` growth (`XAUDIO2_MAX_VOICES = 1024`, `XAUDIO2_MAX_PENDING_OPS = 4096`, `XAUDIO2_MAX_ENGINE_CALLBACKS = 64`), returning `E_OUTOFMEMORY` cleanly when full.
   - Switched raw guest output writes in `voice_get_effect_state`, `voice_get_volume`, `src_get_frequency_ratio`, and `master_get_channel_mask` to `ptr::write_unaligned`.

3. **`crates/al-hle/src/dwrite_com.rs` (3 bugs fixed):**
   - Guarded `units_per_em` divisions with `.max(1)` in `recompute_layout` and `extract_layout_from_state`, and sanitized `DwriteInlineObjectMetrics` (`width`, `height`, `baseline`) for finiteness and safe bounds so `Inf`/`NaN` inline metrics cannot poison layout dimensions.
   - Hardened `dw_tf_set_line_spacing_impl` to reject negative `line_spacing` and oversized `line_spacing` / `baseline` values (`> MAX_DWRITE_FONT_SIZE`) that previously overflowed proportional line height to `Inf`.
   - Capped `TextLayoutState::overrides` at `DWRITE_MAX_TEXT_RANGE_OVERRIDES` (`4096`) in `push_range_override`, preventing unbounded memory growth and quadratic `O(N * M)` layout DoS.

4. **`crates/al-hle/src/d3d12_com.rs` & `crates/al-hle/src/d3d11_com.rs` (4 bugs fixed):**
   - Added `validate_d3d12_resource_desc` in `d3d12_dev_create_committed_resource_core` rejecting `dimension == 0` (`D3D12_RESOURCE_DIMENSION_UNKNOWN`), `dimension > 4`, `width == 0`, oversized texture dimensions (`> 16_384`), `mip_levels > 16`, and `depth_or_array_size > 2048`. Also clamped `mips` and `slices` in `compute_resource_total_bytes`, eliminating both a 4.29-billion-iteration subresource loop DoS and a 1 GiB `dimension == 0` backing-buffer OOM bypass caught by the new D3D/DWrite fuzzer.
   - Replaced raw `.is_null()` checks with `is_valid_mut_ptr` in `d3d12_dev_create_reserved_resource_core` and `d3d12_heap_get_cpu_start_impl` so low non-null guest pointers (`< 0x10000`) never dereference.
   - Added subresource index bounds validation to the immediate-context path of `d3d11_com::ctx_map_impl` (`Buffer`, `Texture2D`, and `Texture3D`), returning `E_INVALIDARG` on out-of-range subresources.

5. **`crates/al-runtime/src/diagnostics.rs` (3 bugs fixed):**
   - Updated `path_has_parent_traversal` to inspect segments split on both `/` and `\`, fixing a cross-platform gap where Windows backslash traversal (`..\plugins`, `a\..\b`) was missed on Linux hosts.
   - Sanitized `exception_name`, `signal_name`, `access_kind`, and `module_name` via `redact_and_sanitize_diagnostic` inside `GuestFaultDiagnostic::format_text` (matching `to_json`).
   - Hardened `validate_cli_path` to reject ASCII control characters and paths exceeding `MAX_CLI_PATH_BYTES` (`32_767`).

6. **`crates/al-runtime/src/external_exec.rs` & `crates/al-runtime/src/linux64_exec.rs` (3 bugs fixed):**
   - Stripped interior NUL bytes and capped parsed tokens at `MAX_GUEST_ARGS` (`4096`) in `parse_guest_args_string`.
   - Routed `external_exec::escape_json` through `redact_and_sanitize_diagnostic` so secrets embedded in inspected binary names or hardware strings are redacted in JSON reports.
   - Rejected interior NUL bytes and paths exceeding `MAX_GUEST_PATH_BYTES` (`32_767`) in `linux64_exec::normalize_guest_path` and `normalize_backslash_posix_path`.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suite

Added 11 integration tests (7 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses running on explicit `1 MiB` thread stacks with zero panics and `< 0.4s` combined runtime) across two test binaries:

- `crates/al-hle/tests/entry877_audio_dwrite_com_hardening_fuzz.rs`:
  - `entry877_wasapi_capture_sink_and_resampler_bounds`
  - `entry877_xaudio2_loop_range_and_pending_op_caps`
  - `entry877_dwrite_line_spacing_and_override_cap`
  - `entry877_d3d12_d3d11_resource_and_map_bounds`
  - `fuzz_1000_audio_wasapi_xaudio2_x3daudio_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_dwrite_layout_d3d11_d3d12_com_bounds_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-runtime/tests/entry877_runtime_paths_exec_hardening_fuzz.rs`:
  - `entry877_diagnostics_backslash_traversal_sanitization_and_cli_path_bounds`
  - `entry877_parse_guest_args_nul_strip_and_cap_and_json_redaction`
  - `entry877_seh_unwind_table_and_pdata_bounds`
  - `fuzz_1000_cli_args_paths_and_diagnostics_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_1000_pe64_inspect_seh_unwind_and_scope_table_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry877_audio_dwrite_com_hardening_fuzz -j 3 -- --nocapture`: PASS (6/6, 0.16s).
  - `cargo test -p al-runtime --test entry877_runtime_paths_exec_hardening_fuzz -j 3 -- --nocapture`: PASS (5/5, 0.19s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test entry877_audio_dwrite_com_hardening_fuzz -j 3`: PASS (1,325/1,325 unit + 6/6 Entry #877, 13.37s + 0.06s).
  - `cargo test -p al-runtime --lib --test entry877_runtime_paths_exec_hardening_fuzz -j 3`: PASS (287/287 unit + 5/5 Entry #877, 20.58s + 0.20s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check`: PASS.
