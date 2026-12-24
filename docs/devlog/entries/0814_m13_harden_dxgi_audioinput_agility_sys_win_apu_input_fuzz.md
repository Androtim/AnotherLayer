# Entry #814: M13 Hardening Audit & 4x 1,000-Case Fuzz Harnesses for `d3d12_com_dxgi`, `audio_input_com`, `d3d12_agility`, `sys_services`, `window`, `audio_apu`, and `input`

**Date:** 2026-12-24
**Branch:** `entry814-m13-harden-dxgi-audioinput-agility-sys-win-apu-input-fuzz`
**Milestone:** M13 (defensive hardening across DXGI COM, `audio_input_com`, D3D12 Agility SDK, system services, window runtime, audio APU/mixer, and controller input runtime, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

33 bugs fixed across 7 modules:

1. **`crates/al-hle/src/d3d12_com_dxgi.rs` (6 bugs fixed):**
   - Upgraded raw guest pointer checks from `.is_null()` to canonical range checks (`is_valid_mut_ptr` / `is_valid_ptr`) across `GetParent` (factory/adapter/output/swapchain), `GetLastPresentCount`, `GetHwnd`, `SetBackgroundColor`/`GetBackgroundColor`, `SetMatrixTransform`/`GetMatrixTransform`, `GetContainingOutput`, and `CheckColorSpaceSupport`, and zeroed `*pp_swapchain` when `p_fs_desc` is invalid in `CreateSwapChainForHwnd`.
   - Enforced live table caps: `MAX_DXGI_SWAPCHAINS` (64) in `create_swapchain_common`, `MAX_WINDOW_ASSOCIATIONS` (256) in `MakeWindowAssociation`, and `MAX_BUDGET_NOTIFICATIONS` (256) plus `INVALID_HANDLE_VALUE` rejection in `RegisterVideoMemoryBudgetChangeNotificationEvent`.
   - Rejected oversized `buffer_count > DXGI_MAX_SWAP_CHAIN_BUFFERS` (16) in `ResizeBuffers`.
   - Validated that `obj.id` resolves to a live swapchain entry before creating or duplicating an OS event handle in `GetFrameLatencyWaitableObject` (preventing Windows kernel handle leaks on invalid swapchain objects), and returned `E_INVALIDARG` on missing swapchain entries across swapchain getters/setters.
   - Rejected non-finite floats (`NaN` / `Inf`) in `SetBackgroundColor` and `SetMatrixTransform`.
   - Added checked `w * h * 4` buffer-length validation in `write_rgba8_png_file`, a 64 MiB file cap in `capture_ref_png_file_fingerprint`, and checked `.get_mut()` indexing in `SetVideoMemoryReservation`.

2. **`crates/al-hle/src/audio_input_com.rs` (5 bugs fixed):**
   - Added canonical x86_64 guest address validation (`0x10000..=0x0000_7FFF_FFFF_FFFF`) and alignment checks in `as_com` and `release_com_ptr`, plus magic zeroing before `Box::from_raw`.
   - Replaced wrapping `fetch_add(1) + 1` / `fetch_sub(1)` COM refcounting with saturating CAS helpers in `com_query_interface`, `com_add_ref`, and `release_com_ptr`.
   - Upgraded all COM vtable out/in pointer guards and `XAudio2Buffer::p_audio_data + audio_bytes` range checks to canonical bounds, and verified `AudioInputComKind` matches the invoked interface method.
   - Eliminated resampling OOM bombs and `NaN` propagation in `decode_pcm_to_stereo_48k` and `source_voice_submit_bytes` via `MAX_SOURCE_BUFFER_BYTES` (16 MiB), `MAX_RESAMPLED_FRAMES` (480,000), `MAX_PENDING_VOICE_SAMPLES` (960,000), finite `freq_ratio` sanitization, sample-rate clamping (`8_000..=384_000`), and destroyed-voice rejection.
   - Capped live tables at `MAX_SOURCE_VOICES` (256) and 4,096 controller reading entries, and clamped mastering voice channels (`1..=8`) and sample rate (`8_000..=384_000`).

3. **`crates/al-hle/src/d3d12_agility.rs` (5 bugs fixed):**
   - Added canonical x86_64 guest pointer and alignment guards across `read_guid_safe`, `read_cstr_safe`, `valid_sdk_config`, `valid_deserializer`, `D3D12GetInterface`, `D3D12GetDebugInterface`, `CreateDeviceFactory`, `GetRootSignatureDescAtVersion`, and `create_deserializer_common`.
   - Replaced wrapping COM refcounting with saturating CAS `AddRef` and safe `Release` (zeroing magic before drop) on both `SdkConfigComObject` and `RootSigDeserializerComObject`.
   - Hardened `D3D12EnableExperimentalFeatures` with `MAX_EXPERIMENTAL_FEATURES` (64) and canonical pointer consistency checks for `p_config_structs` and `p_config_struct_sizes`.
   - Hardened `decode_dxbc_rts0_payload` and `decode_alrs_payload` to reject oversized chunk/parameter/range/sampler counts instead of silently truncating, with `checked_add` and `checked_mul` on all byte offsets.
   - Rejected `sdk_version == 0` and non-null invalid `sdk_path` pointers in `ID3D12SDKConfiguration::SetSDKVersion`, capping stored path length at 1,024 bytes.

4. **`crates/al-hle/src/sys_services.rs` (5 bugs fixed):**
   - Capped `OutputDebugStringA/W` entries at `MAX_DEBUG_STRING_BYTES` (4,096) and `set_command_line` at `MAX_COMMAND_LINE_BYTES` (32,768) using UTF-8 char-boundary truncation.
   - Capped `sandbox_env` at `MAX_SANDBOX_ENV_VARS` (1,024), rejecting empty or > 256-byte keys and capping values at 32,768 bytes.
   - Capped `pdata_modules` at `MAX_PDATA_MODULES` (512), per-module `RUNTIME_FUNCTION` tables at `MAX_PDATA_FUNCTIONS_PER_MODULE` (131,072), and ignored zero-sized images in `register_unwind_table`.
   - Capped `providers` at `MAX_STORAGE_PROVIDERS` (256) and `containers` at `MAX_STORAGE_CONTAINERS` (1,024).
   - Hardened storage sandbox paths and I/O: capped segment names at 128 bytes, rejected trailing dots/spaces and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`), enforced `MAX_STORAGE_BLOB_BYTES` (16 MiB) on both `write_blob` and `read_blob` (via metadata check before read), and capped `list_blobs` at 4,096 entries.

5. **`crates/al-hle/src/window.rs` (5 bugs fixed):**
   - Enforced `MAX_LIVE_WINDOWS` (512) in `create_window_for_class` and pruned destroyed entries with empty queues once `entries.len() >= MAX_TOTAL_WINDOW_ENTRIES` (1,024).
   - Capped `class_name` (256 bytes) and `title` (4,096 bytes) with UTF-8 char-boundary truncation, and clamped window dimensions to `MAX_WINDOW_EXTENT` (16,384) across creation, placement, and resize paths.
   - Capped per-window `post_message` queues at `MAX_WINDOW_MESSAGES` (4,096), bounded internal `Messages::push_back` at `MAX_WINDOW_MESSAGES + 64`, and bounded `pending_resizes` at 64 entries.
   - Fixed `win.queued_keys -= 1` underflow hazard in `poll_message` with `saturating_sub(1)`, and cleared `queued_keys` and `pending_resizes` in `destroy_window`.
   - Replaced direct map indexing `self.entries[&hwnd]` in `WindowQueues::clear_keys` with checked `.get(&hwnd)`.

6. **`crates/al-hle/src/audio_apu.rs` (5 bugs fixed):**
   - Clamped `StereoPcmRingBuffer::new(capacity_frames)` to `1..=MAX_MIXER_RING_FRAMES` (262,144 frames) to eliminate OOM bombs.
   - Capped `AudioMixerEngine::submit_voice` at `MAX_MIXER_VOICES` (256) and `MAX_MIXER_VOICE_SAMPLES`, and clamped `mix_frames` `frame_count` to `MAX_MIX_QUANTUM_FRAMES` (65,536) to eliminate `frame_count * 2` overflow and huge temporary buffers.
   - Clamped `AudioSink::write_stereo_f32` return values in `flush_ring_to_sink` against available pending frames to eliminate `drain(..accepted_samples)` out-of-bounds panics, and bounded `pending_sink_samples`.
   - Fixed `ApuAlloc` panic on `alignment > (1 << 31)` (where `next_power_of_two()` panicked in debug / returned 0 in release) by enforcing `MAX_APU_ALIGNMENT` (16 MiB), `MAX_APU_ALLOCATIONS` (16,384), and checked alignment/address arithmetic.
   - Replaced wrapping `(pool_id as u32) * 0x10000` with `saturating_mul` in `acp_hal_allocate_shape_contexts`, capped `shape_pools` (1,024), `xapu` pending `results` (4,096), `xdsp_sessions` (256), and `max_streams` (`1..=1024`).

7. **`crates/al-hle/src/input.rs` (2 bugs fixed):**
   - Guarded Linux `publish_evdev` against out-of-bounds `index >= XINPUT_MAX_SLOTS` before indexing `slots[index]`.
   - Guarded controller instance handle allocation against zero handle wraparound and `created_instances` overflow.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 9 integration tests (5 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses) in `crates/al-hle/tests/entry814_dxgi_audioinput_agility_sys_win_apu_input_fuzz.rs`:

- `entry814_dxgi_swapchain_caps_pointer_guards_and_finite_checks`
- `entry814_agility_pointer_guards_refcount_and_oversized_root_sig_rejection`
- `entry814_audio_input_com_resampling_bomb_destroyed_voice_and_pointer_guards`
- `entry814_window_and_sys_services_caps_reserved_names_and_queue_flood_guards`
- `entry814_audio_apu_alignment_overflow_ring_cap_sink_clamping_and_input_guards`
- `entry814_fuzz_1000_dxgi_and_agility_swapchain_and_rootsig_ops` (1,000/1,000 ok)
- `entry814_fuzz_1000_audio_input_com_and_input_ops` (1,000/1,000 ok)
- `entry814_fuzz_1000_window_and_sys_services_ops` (1,000/1,000 ok)
- `entry814_fuzz_1000_audio_apu_heap_dsp_and_mixer_ops` (1,000/1,000 ok)

## Verification

- **Formatting:** `cargo fmt --all -- --check`: PASS.
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `D:\AnotherLayer-cache\target-cpu-slot3`):**
  - `cargo clippy -p al-hle --test entry814_dxgi_audioinput_agility_sys_win_apu_input_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry814_dxgi_audioinput_agility_sys_win_apu_input_fuzz -j 2 -- --nocapture`: PASS (9/9).
  - `cargo test -p al-hle --lib -j 2 -- dxgi audio_input agility sys_services window audio_apu input`: PASS (115/115).
- **WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-hle --test entry814_dxgi_audioinput_agility_sys_win_apu_input_fuzz --lib -j 2 -- -D warnings`: PASS.
  - `cargo test -p al-hle --test entry814_dxgi_audioinput_agility_sys_win_apu_input_fuzz -j 2 -- --nocapture`: PASS (9/9).
- **Repository policy & devlog checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-814`: PASS.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-814`: PASS.
