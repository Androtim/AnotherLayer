# Entry #615: M13 Media Foundation ByteStream, SourceReader, 2DBuffer, and Transform Deep Verification

**Date:** 2026-12-22
**Branch:** `entry615-m13-mf-bytestream-mft-and-2dbuffer-depth`
**Crates touched:** `al-hle` (`crates/al-hle/src/mfplat_com.rs`)

## Summary

Verified Media Foundation streaming, contiguous sample buffers, 2D video surface buffers, and audio transform activation/processing using a real Win64 C++ test app (`m13_mf_stream_mft_app.exe`) running under `al-run`. Note that this repository stores Media Foundation COM interfaces in `crates/al-hle/src/mfplat_com.rs` and transforms in `crates/al-hle/src/mfplat_mft.rs` (there is no `mf_com.rs`). Made `IMFByteStream::IsEndOfStream` return `MF_E_INVALIDREQUEST` after `Close`, added a headless-CI-safe unit test, and documented an export-shadowing bug found in `win64_os_ext/gui_apps_batch9.rs` (left untouched due to strict file disjointness).

## Changes

- **`IMFByteStream::IsEndOfStream` closed-stream handling (`crates/al-hle/src/mfplat_com.rs`):**
  - Updated `mf_bs_is_eos_impl` to return `MF_E_INVALIDREQUEST` after `Close`, matching `Read`, `Write`, `Seek`, `SetCurrentPosition`, `SetLength`, and `Flush`.
- **Unit test (`crates/al-hle/src/mfplat_com.rs`):**
  - Added `mfplat_com::tests::bytestream_closed_eos_and_standalone_2dbuffer` (holding `crate::win64_os_ext::lock_global_os_ext_for_test()`), covering `IMFByteStream` capabilities, length, position, seek, read, EOF, and closed-stream error codes, plus standalone `MFCreateDXGISurfaceBuffer(IID_IUNKNOWN, null, ...)` queried for `IID_IMF_2D_BUFFER` with `Lock2D`, `IsContiguousFormat`, `GetContiguousLength`, and `Unlock2D`.

## Finding Left for Follow-Up (Disjointness)

- **Shadowed export in `crates/al-hle/src/win64_os_ext/gui_apps_batch9.rs`:**
  - `gui_apps_batch9.rs` lines 656-671 and 723-725 register a legacy stub `hle_mf_create_dxgi_surface_buffer` for `("mfplat.dll", "MFCreateDXGISurfaceBuffer")` that returns `E_INVALIDARG` (`0x80070057`) for null surfaces and `E_NOTIMPL` for non-null surfaces, shadowing the real `mfplat_com::MFCreateDXGISurfaceBuffer` implementation during guest PE64 import resolution.
  - Because `win64_os_ext/` is owned by sibling work on this branch batch, it was not modified here. Removing that shadowing entry in a follow-up commit will make standalone guest `MFCreateDXGISurfaceBuffer` calls succeed.

## Verification

- **Win64 C++ app (built with Zig `x86_64-windows-gnu`, stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w89_615/`):**
  - `m13_mf_stream_mft_app.exe` passed **47/48** checks under `al-run` (`hle_errors=0`, `unresolved=0`, `live_com_leaked=0`):
    - Section A (`IMFByteStream` via `MFCreateFile`): 15/15 passed (`GetCapabilities`, `GetLength`, `GetCurrentPosition`, `SetCurrentPosition`, `Seek`, `Read`, `IsEndOfStream`, `Close`, post-close read failure).
    - Section B (`MFCreateSourceReaderFromByteStream` & `IMFSample::ConvertToContiguousBuffer`): 8/8 passed (Y4M 3-frame payload and monotonic timestamps + EOS, custom C++ COM `IMFByteStream` with forced 257-byte short reads over synthetic RIFF/WAVE PCM, and 3-part `ConvertToContiguousBuffer` merge).
    - Section C (`IMF2DBuffer` & `IMFDXGIDeviceManager`): 12/13 passed (video buffers from `IMFSourceReader` with `MF_SOURCE_READER_D3D_MANAGER` passed `QueryInterface(IID_IMF2DBuffer)`, `Lock2D`, `IsContiguousFormat`, `GetContiguousLength`, `ContiguousCopyTo`, `ContiguousCopyFrom`, and `Unlock2D`; only standalone `MFCreateDXGISurfaceBuffer` failed with `0x80070057` due to the `gui_apps_batch9.rs` stub noted above).
    - Section D (`IMFTransform` via `MFTEnumEx`): 10/10 passed (`MFTEnumEx(MFT_CATEGORY_AUDIO_EFFECT)` -> `ActivateObject` -> `GetStreamCount` -> `GetInputAvailableType`/`SetInputType` -> `GetOutputAvailableType`/`SetOutputType` -> `ProcessInput` -> `GetOutputStreamInfo` -> `ProcessOutput` non-zero output).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings` and `cargo test -p al-hle --lib mfplat_com -q` run before commit.
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):**
  - `cargo fmt --all -- --check`, `cargo clippy -p al-hle --tests -j 2 -- -D warnings`, `cargo test -p al-hle --lib -q`, `cargo run -p xtask -- policy`, and `cargo run -p xtask -- devlog-check` run before commit.
