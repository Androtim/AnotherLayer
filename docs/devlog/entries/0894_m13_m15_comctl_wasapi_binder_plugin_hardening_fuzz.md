# Entry #894: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for PR #102 COMCTL32 StatusBar/ListView, PR #105 WASAPI Capture/XAudio2 Resampling, and `al-runtime` Binder/Forwarder/Plugin-Loader

**Date:** 2027-01-01
**Branch:** `entry894-m13-m15-comctl-wasapi-binder-plugin-hardening-fuzz`
**Milestone:** M13 / M15 (deep defensive hardening of newly merged PR #102 COMCTL32 StatusBar/ListView, PR #105 WASAPI `IAudioCaptureClient` and XAudio2 multi-rate resampling, plus `al-runtime` binder, export forwarder, and plugin loader, backed by deterministic regression tests and 4x 1,000-case 1 MiB stack fuzz harnesses)

## Summary

Audited and hardened newly landed community PR surfaces and remaining `al-runtime` ABI/loader surfaces across 5 source modules in `al-hle` and `al-runtime`:

1. **`crates/al-hle/src/audio_wasapi.rs` (PR #105 WASAPI `IAudioCaptureClient` & core pointer safety):**
   - Added canonical x86_64 user-space upper bounds (`0x10000..=0x0000_7FFF_FFFF_FFFF`) to `parse_wave_format_ex`, `valid_ptr`, and `valid_mut_ptr` so non-canonical or kernel-space guest pointers (such as `usize::MAX` or `0xDEAD_BEEF_DEAD_BEEF`) are rejected cleanly instead of faulting on dereference.
   - Hardened `AudioClientCore::capture_push_stereo_48k` against zero sample rates/channels/block alignment, `u64` multiplication overflow, and uncapped output allocations by computing `out_frames` in `u128`, clamping to `MAX_RESAMPLED_STEREO_FRAMES`, and checking `checked_mul` for interleaved and frame byte capacities.
   - Fixed a use-after-free in `ac_reset`: `IAudioClient::Reset` now checks `core.capture_acquired` and returns `AUDCLNT_E_BUFFER_OPERATION_PENDING` while a guest holds an acquired `IAudioCaptureClient::GetBuffer` pointer.
   - Switched `cc_get_buffer` and `cc_get_next_packet_size` to `ptr::write_unaligned` for guest out-pointers and added `checked_mul` + staging bounds guards in `rc_get_buffer` and `rc_release_buffer`.

2. **`crates/al-hle/src/xaudio2_com.rs` (PR #105 XAudio2 multi-rate resampling):**
   - Added `MAX_RESAMPLED_FRAMES` (`1_048_576`) anti-OOM cap and switched `resampled_frame_count` to `u128` arithmetic so extreme sample-rate ratios cannot overflow `u64` or exhaust memory.
   - Hardened `resample_frames` against zero `src_sr`/`dst_sr` (division-by-zero / `Inf` step), short input slices (`avail_frames = (input.len() / src_ch).min(src_frames)`), and non-finite input samples.
   - Added finite/positive `step` guards in `EngineState::mix_into` and checked buffer length/allocation bounds in `EngineState::route_buffer`.

3. **`crates/al-runtime/src/linux64_exec.rs` (PR #102 COMCTL32 StatusBar & ListView):**
   - Enforced full canonical user-space pointer range checks (`0x10000..=0x0000_7FFF_FFFF_FFFF` with checked span end) on `lparam` in `SB_SETPARTS`, `SB_GETPARTS`, `SB_GETBORDERS`, and `SB_GETRECT` so high/non-canonical `i64` values cannot fault.
   - Skipped string dereference in `SB_SETTEXTA/W` when `SBT_OWNERDRAW` (`0x1000`) is set, matching the Win32 contract where `lparam` is an application-defined cookie.
   - Replaced the O(`virtual_count`) linear scan in `LVM_GETNEXTITEM` (up to 1,000,000 `HashMap` lookups under the global ListView mutex) with an O(`lv.item_states.len()`) scan over `lv.item_states`.
   - Evicted zero-state entries and capped `lv.item_states` at 4,096 entries in `LVM_SETITEMA/W` and `LVM_SETITEMSTATE`, and returned `-1` when `LVM_INSERTITEM` (4,096 rows) or `LVM_INSERTCOLUMN` (64 columns) reaches its cap.

4. **`crates/al-runtime/src/plugin_loader.rs` (plugin containment & manifest hardening):**
   - Hardened `PluginRegistry::load_discovered_internal` to validate `item.plugin_dir` before canonicalization (rejecting empty paths, NUL bytes, `..` traversal, symlinks/reparse points, and non-directories) so crafted `DiscoveredPlugin` values cannot bypass containment.
   - Rejected both `/` and `\` path separators in `manifest.entry_library` on all platforms so Windows-style traversal payloads (such as `..\evil.so`) are rejected consistently on Linux as well.

5. **`crates/al-runtime/src/binder.rs` (Win64 ABI user-pointer upper bound):**
   - Corrected `win64_abi_mem::MAX_VALID_USER_ADDR` from non-canonical `0x0100_0000_0000_0000` to the canonical x86_64 user-space limit `0x0000_7FFF_FFFF_FFFF`, and guarded timer/counter out-pointer writes with `is_canonical_user_range`.

## New Regression & 4x 1,000-Case 1 MiB Stack Fuzz Suite

Added 11 integration tests (7 deterministic regression tests + 4x 1,000-case deterministic fuzz harnesses on explicit `1 MiB` thread stacks) plus a Linux COMCTL32 StatusBar/ListView regression + 1,000-case 1 MiB stack unit fuzz test:

- `crates/al-hle/tests/entry894_wasapi_capture_xaudio2_hardening_fuzz.rs`:
  - `wasapi_capture_rejects_noncanonical_and_bogus_pointers_cleanly`
  - `wasapi_reset_rejects_pending_capture_buffer_preventing_uaf`
  - `wasapi_capture_release_mismatch_double_release_and_zero_requeue`
  - `xaudio2_multi_rate_resampling_and_extreme_parameters_regression`
  - `fuzz_wasapi_capture_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_xaudio2_resampling_and_voices_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-runtime/tests/entry894_comctl_binder_plugin_hardening_fuzz.rs`:
  - `export_forwarder_rejects_cycles_depth_overflow_and_invalid_rvas`
  - `plugin_loader_rejects_crafted_plugin_dir_traversal_backslash_and_deep_json`
  - `binder_rejects_malformed_pe_overflows_and_static_tls_bounds`
  - `fuzz_export_forwarder_and_binder_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
  - `fuzz_plugin_loader_and_manifest_1000_cases_on_1mib_stack` (1,000 cases, 1 MiB stack)
- `crates/al-runtime/src/linux64_exec/tests.rs`:
  - `entry894_comctl32_statusbar_listview_hardening_and_1mib_fuzz` (regression + 1,000 cases, 1 MiB stack)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test entry894_wasapi_capture_xaudio2_hardening_fuzz -j 3`: PASS (6/6, 0.01s).
  - `cargo test -p al-runtime --test entry894_comctl_binder_plugin_hardening_fuzz -j 3`: PASS (5/5, 0.12s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test entry894_wasapi_capture_xaudio2_hardening_fuzz -j 3`: PASS (1,348/1,348 unit + 6/6 Entry #894).
  - `cargo test -p al-runtime --lib --test entry894_comctl_binder_plugin_hardening_fuzz -j 3`: PASS (290/290 unit [2 ignored] + 5/5 Entry #894, 0.02s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check`: PASS.
