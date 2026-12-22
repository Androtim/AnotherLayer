# Entry #590: Real-App Fixes for `MSVCP140` Console Output, `--inspect-only` `VCRUNTIME140` Parity, and `WASAPI` Event Signaling

**Date:** 2026-12-22  
**Branch:** `entry590-m12-fix-msvcp140-stdout-vcruntime-inspect-and-wasapi-openal`  
**Milestone:** M12 (App Compatibility)

## Summary

This focused bug-fix pass closed three real issues surfaced during recent compatibility checks on `RenderDoc`, `Tracy Profiler`, and `LOVE 2D`:

1. **`MSVCP140.dll` `std::cout` / `std::cerr` silent output drop** (seen on `renderdoccmd.exe --version` and `--help` in Entry #589)
2. **`--inspect-only` false-positive unresolved `VCRUNTIME140.dll` entries** (seen on `tracy-profiler.exe` in Entry #588)
3. **Missing `IAudioClient::SetEventHandle` event signaling in `audio_wasapi.rs`** (seen as `ALCwasapiPlayback_mixerProc: WaitForSingleObjectEx error: 0x102` in `love.exe` 11.5 in Entry #588)

Zero external crates were added, and no files outside `crates/al-hle/`, `crates/al-runtime/`, and this devlog entry were modified.

## What Changed and Why

### 1. `MSVCP140.dll` `std::cout` / `std::cerr` Output
Previously, `hle_streambuf_xsputn`, `hle_streambuf_sputn`, and `hle_streambuf_sputc` in `crates/al-hle/src/win64_os_ext/msvcp140_ext.rs` and `hle_sb_xsputn` in `crates/al-hle/src/win64_os_ext/human_cpp_batch2.rs` discarded the incoming buffer pointer and only returned the byte count. That meant MSVC C++ console tools using `std::cout` or `std::cerr` exited cleanly with empty output.

- Gave `CERR_OBJ` its own `CERR_STREAMBUF_OBJ` singleton so stdout and stderr are tracked separately instead of sharing one buffer object.
- Added safe bounded helpers (`std_streambuf_kind`, `std_ostream_kind`, `write_std_stream_bytes`, `flush_std_stream`, and `try_write_std_streambuf`, capped at 16 MiB per write) in `human_cpp_batch2.rs`.
- Wired `hle_sb_xsputn`, `hle_sb_overflow`, `hle_sb_sync`, `hle_ostream_put`, `hle_ostream_write`, and `msvcp140_ext::{hle_streambuf_xsputn, hle_streambuf_sputn, hle_streambuf_sputc}` to write to host stdout/stderr **only** when the `this` pointer matches the built-in `std::cout` or `std::cerr` singletons, leaving custom `std::stringstream` and user-defined buffers untouched.
- Added headless-CI-safe unit tests in both `human_cpp_batch2.rs` and `msvcp140_ext.rs`.

### 2. `--inspect-only` Static Audit Parity for `VCRUNTIME140.dll`
`crates/al-runtime/src/linux64_exec/symbol_table.rs` already routed `__intrinsic_setjmp`, `__intrinsic_setjmpex`, `_setjmp`, `longjmp`, `__std_terminate`, and `__CxxFrameHandler` for `vcruntime140.dll` / `vcruntime140_1.dll`, while the static `--inspect-only` allowlist in `crates/al-runtime/src/external_exec.rs` omitted them.

- Added all six names to the `vcruntime140.dll | vcruntime140_1.dll` branch in `external_exec.rs` and expanded the matching catalog test list.

### 3. Event-Driven `WASAPI` Signaling for OpenAL Soft
`crates/al-hle/src/audio_wasapi.rs` stored the guest handle passed to `IAudioClient::SetEventHandle` but never signaled it, causing event-driven audio threads (such as OpenAL Soft's `ALCwasapiPlayback_mixerProc` inside `love.exe`) to hit `WAIT_TIMEOUT` (`0x102`).

- Added a cross-platform `set_event_signal_hook` callback in `audio_wasapi.rs` and wired `LinuxExecEnv` in `crates/al-runtime/src/linux64_exec.rs` to route it to `env.threading.set_event`.
- Converted `AudioClientCore::event_handle` to `Arc<AtomicUsize>` and updated `start_pump`, `stop_pump`, and `run_wasapi_pump` to signal the registered event handle on `Start`, on each 10 ms period tick or drained chunk, and on `Stop` / pump exit.
- Added a headless-CI-safe unit test (`guest_wasapi_signals_event_handle_on_start_period_and_stop`) using `SharedCaptureSink` and verifying clean thread shutdown.

## Verification

- `renderdoccmd.exe --version`: printed `renderdoccmd x64 v1.47 built from b0e1370309f7d7bf986a73830446ca39d9b8c1fd` (`exit_code=0`).
- `renderdoccmd.exe --help` and `renderdoccmd.exe help`: printed the full RenderDoc command usage menu (`exit_code=0`).
- `tracy-profiler.exe --inspect-only`: reported `Linux HLE Import Coverage: handled=504/504 unresolved=0` and `VCRUNTIME140.dll total=20 hle=0 host=20 stub=0 unresolved=0` (clearing all 3 false positives).
- `love.exe --version`: exited cleanly with `exit_code=0`.
- `cargo fmt --all` and `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`: passed with 0 warnings.
- `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`: passed.
- `cargo test -p al-hle --lib -q`: passed (1052 passed, 0 failed, 1 ignored).
