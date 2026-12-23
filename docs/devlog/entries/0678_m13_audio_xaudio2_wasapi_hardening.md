# Entry #678: M13 Audio Hardening for XAudio2 and WASAPI

## Summary

Audited and hardened the built-from-scratch `XAudio2` (`crates/al-hle/src/xaudio2_com.rs`) and `WASAPI` (`crates/al-hle/src/audio_wasapi.rs`) audio paths for M13 interactive and multimedia application compatibility.

### XAudio2 (`crates/al-hle/src/xaudio2_com.rs`)

- **Cross-engine voice isolation:** Verified `Arc::ptr_eq` between source and destination engines in `read_send_list`, `voice_set_output_matrix`, `voice_get_output_matrix`, `voice_set_output_filter_parameters`, and `voice_get_output_filter_parameters` so colliding `voice_id` values across separate `IXAudio2` instances cannot cross-route or mutate each other.
- **Send-graph cycle and stage validation:** Added `EngineState::would_create_send_cycle` and enforced self-send rejection, multi-hop cycle rejection, and strict ascending `ProcessingStage` order for submix-to-submix sends in `read_send_list` / `voice_set_output_voices`. Also rejected `VoiceKind::Source` as a destination in `voice_set_output_matrix` and `voice_set_output_filter_parameters`.
- **Bounds and memory accounting fixes:**
  - Added channel-count bounds checks (`1..=XAUDIO2_MAX_AUDIO_CHANNELS`) in `voice_get_output_matrix` so bogus oversized dimensions cannot trigger huge fallback matrix allocations.
  - Fixed a `owned_buffer_bytes` accounting leak in `EngineState::mix_into` when popping zero-length (`play_end == 0`) buffers.
  - Cleared stale deferred `SetEffectEnabled` / `SetEffectParameters` operations when `voice_set_effect_chain` replaces a voice's effect chain.
- **New unit and stress tests:**
  - `xaudio2_send_graph_cycle_rejection_and_null_reset`
  - `xaudio2_output_matrix_upmix_and_bounds`
  - `xaudio2_effect_chain_lifecycle_and_deferred_ops`
  - `xaudio2_streaming_loops_flush_and_callback_order`
  - `xaudio2_fuzz_1000_waveformat_and_buffer_no_panics`

### WASAPI (`crates/al-hle/src/audio_wasapi.rs`)

- **Format negotiation and validation:**
  - Hardened `parse_wave_format_ex` to validate the full 16-byte `KSDATAFORMAT_SUBTYPE_PCM` and `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` GUIDs, reject `wValidBitsPerSample > wBitsPerSample`, and reject mismatched non-zero `nBlockAlign`.
  - Updated `IAudioClient::IsFormatSupported` to validate `share_mode` and `p_format`, and in shared mode return `S_FALSE` with a `CoTaskMemAlloc`-backed 48 kHz stereo `f32` `WAVEFORMATEXTENSIBLE` closest match when `ppClosestMatch` is non-null.
- **Overflow safety and state-machine guards:**
  - Clamped `hns_buffer_duration` frame math in `i128` before casting to `usize` in `ac_initialize`, and reset volume, mute, channel volume, and clock state on initialization.
  - Added `AUDCLNT_E_NOT_INITIALIZED` guard in `rc_release_buffer`.
- **Added `IAudioClock`, `ISimpleAudioVolume`, and `IChannelAudioVolume`:**
  - Wired all three interfaces into `IAudioClient::GetService` and `matches_iid`.
  - Implemented `IAudioClock` (`GetFrequency`, monotonic `GetPosition` with optional QPC timestamp, `GetCharacteristics`).
  - Implemented `ISimpleAudioVolume` (`SetMasterVolume` / `GetMasterVolume` with finite `[0.0, 1.0]` validation, `SetMute` / `GetMute`) and `IChannelAudioVolume` (`GetChannelCount`, `SetChannelVolume` / `GetChannelVolume`, `SetAllVolumes` / `GetAllVolumes` with count and bounds checks), applying gain and mute during `rc_release_buffer`.
- **New unit and stress tests:**
  - `wasapi_is_format_supported_shared_closest_match_and_extensible`
  - `wasapi_audio_clock_and_volume_interfaces`
  - `wasapi_state_machine_validation`
  - `wasapi_fuzz_1000_ring_wraparound_silence_and_formats`

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-hle --lib xaudio2 -- --nocapture`: 18 passed, 0 failed (0.14s).
  - `cargo test -p al-hle --lib wasapi -- --nocapture`: 15 passed, 0 failed (0.09s).
  - `cargo test -p al-hle --lib -q`: 1115 passed, 0 failed, 1 ignored (12.05s).
- **Policy and devlog checks:** run via `D:\AnotherLayer\target\debug\xtask.exe`.
