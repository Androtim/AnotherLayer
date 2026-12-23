# Entry #649: M13 Rare Video Color Formats (`P010`/`P016`, `YUY2`/`UYVY`, `I420`/`YV12`, `AYUV`) and Media Foundation Edge Cases

## Summary

Added pure-Rust video pixel format conversion paths and Media Foundation Video Processor / `IMF2DBuffer` edge-case handling using Rust `std` only (zero external crates):

1. **Pure-Rust Video Color Converter (`crates/al-hle/src/mfplat_video_color.rs`):**
   - **10-bit `P010` and 16-bit `P016` (BT.2020 / BT.709 / BT.601, limited and full range -> `RGB32`, `ARGB32`, `ABGR32`/`RGBA8`, `RGBA16F`):** Handles top-aligned 10-bit shifts (`word >> 6`), studio/full range scaling, bilinear and nearest chroma upsampling with edge clamping, and a pure-Rust IEEE 754 binary16 (`f16`) encoder/decoder for `RGBA16F` output.
   - **Packed 4:2:2 `YUY2` and `UYVY`:** Supports BT.601, BT.709, and BT.2020 matrices in limited and full ranges, odd-width clamping (trailing macropixel reads `Y0, U, V` and ignores `Y1`), stride-padded rows, and negative bottom-up strides.
   - **Planar 4:2:0 `I420` / `IYUV` and `YV12` + packed 4:4:4 `AYUV`:** Supports `YV12` U/V plane swapping, explicit signed per-plane strides, and `AYUV` (`[V, U, Y, A]`) alpha preservation into `ARGB32`, `ABGR32`, and `RGBA16F` (while forcing opaque alpha `0xFF` for `RGB32`).
   - **Also covers `NV12`** and validates dimensions, minimum row stride, and buffer bounds cleanly.

2. **`MFVideoFormat_*` Constants and `IMF2DBuffer` Negative Stride Hardening (`crates/al-hle/src/mfplat_com.rs`):**
   - Wired `pub(crate) mod mfplat_video_color;` and added `MF_VIDEO_FORMAT_P016`, `MF_VIDEO_FORMAT_YUY2`, `MF_VIDEO_FORMAT_UYVY`, `MF_VIDEO_FORMAT_IYUV`, `MF_VIDEO_FORMAT_YV12`, `MF_VIDEO_FORMAT_AYUV`, `MF_VIDEO_FORMAT_ABGR32`, and `MF_VIDEO_FORMAT_RGBA16F` (`D3DFMT_A16B16G16R16F`).
   - Hardened `MfDxgiBufferState` for negative bottom-up strides (`lPitch < 0` or `bottom_up_when_linear`): `Lock2D` / `GetScanline0AndPitch` return the last memory row pointer and negative pitch clamped safely inside the backing allocation, `IsContiguous` reports `FALSE`, and `ContiguousCopyTo` / `ContiguousCopyFrom` flip rows between bottom-up backing memory and top-down contiguous order.
   - Added unit test `imf2d_buffer_negative_bottom_up_stride_contract` verifying `Lock2D`, `Unlock2D` error-when-unlocked, `GetScanline0AndPitch`, `IsContiguous`, `ContiguousCopyFrom`, `ContiguousCopyTo`, and buffer-too-small handling.

3. **Built-in Video Processor MFT and Transform Lifecycle Contracts (`crates/al-hle/src/mfplat_mft.rs`):**
   - Added `MFT_CATEGORY_VIDEO_PROCESSOR`, `CLSID_AL_VIDEO_PROCESSOR_MFT`, `MF_E_TRANSFORM_STREAM_CHANGE`, and `MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE`, bringing total built-in transforms to 11.
   - Exposed all 9 YUV input formats (`NV12`, `P010`, `P016`, `YUY2`, `UYVY`, `I420`, `IYUV`, `YV12`, `AYUV`) and 4 RGB output formats (`RGB32`, `ARGB32`, `ABGR32`, `RGBA16F`), reading matrix/range/stride media type attributes and `IMF2DBuffer` signed pitch directly from input/output samples.
   - Added dynamic format renegotiation: when an input sample carries updated dimensions or subtype attributes, `ProcessOutput` preserves the queued sample, sets `MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE`, and returns `MF_E_TRANSFORM_STREAM_CHANGE` until `SetOutputType` reconfigures the stream.
   - Hardened `MFT_MESSAGE_COMMAND_FLUSH` and `MFT_MESSAGE_COMMAND_DRAIN`: flush resets queued samples, draining, and pending format-change state while preserving configured types; drain rejects new input with `MF_E_NOTACCEPTING` until remaining output drains back to `MF_E_TRANSFORM_NEED_MORE_INPUT`.
   - Fixed `SetInputType(null)` / `SetOutputType(null)` cleanup across decoder variants and added Opus decoder reset on flush.
   - Added `video_processor_mft_formats_stream_change_flush_and_drain` covering `P010` BT.2020 -> `RGBA16F`, stream-change renegotiation, flush, drain, and bottom-up `IMF2DBuffer` `YUY2` -> `RGBA8`.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 errors, 0 warnings).
  - `cargo test -p al-hle --lib mfplat -q`: 142 passed, 0 failed, 1 ignored (2.23s).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-hle --lib -q`: 1084 passed, 0 failed, 1 ignored (11.40s).
