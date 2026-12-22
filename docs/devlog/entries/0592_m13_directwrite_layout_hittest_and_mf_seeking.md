# Entry 592: M13 DirectWrite Layout/Hit-Testing Verification and Media Foundation `MF_SOURCE_READER_MEDIASOURCE` Fix

**Date:** 2026-12-22
**Branch:** `entry592-m13-directwrite-layout-hittest-and-mf-seeking` (from `f158940`)
**Scope:** `crates/al-hle/src/mfplat_com.rs`, `docs/devlog/entries/0592_m13_directwrite_layout_hittest_and_mf_seeking.md`

## Summary

This entry ran two targeted M13 depth test apps built with Zig (`x86_64-windows-gnu`) and executed under `al-run --exec`:

1. **DirectWrite Font Collection, Glyph Metrics, Wrapping & Hit-Testing (`dwrite_d2d_m13_depth_app.exe`):**
   - Verified `DWriteCreateFactory`, `GetSystemFontCollection` (7 families found), `FindFamilyName` for both `Segoe UI` and `Consolas`, `GetFirstMatchingFont` (Regular, Bold, Italic), `CreateFontFace`, `GetMetrics`, `GetGlyphIndices`, and `GetDesignGlyphMetrics` with non-zero advance widths (for example `Segoe UI` Regular `H=1540, W=2025`, Bold `H=1714, W=2259`, and monospace `Consolas` `H=1233, W=1233`).
   - Verified `CreateTextFormat` + `CreateTextLayout` with `DWRITE_WORD_WRAPPING_WRAP`, leading/center/trailing and near/center/far alignment, bold and italic character ranges, `GetMetrics` (`lineCount=4`), `GetLineMetrics` (line lengths `23 + 26 + 34 + 32 = 115`, matching the full string length), strictly increasing `HitTestTextPosition` X offsets on line 0 (`10` probes, last `x=85.66`), and `HitTestPoint` round-trip back to character position `5` (`inside=1, trailing=0`).
   - Rendered the wrapped paragraph, alignment boxes, and red hit-test marker to a `640x480` Direct2D HWND render target via `DrawTextLayout` and visually inspected the captured PNG. Result: **21/21 PASS**, `hle_errors=0`, `live_com_leaked=0`. No DirectWrite code changes were needed.

2. **Media Foundation Metadata & `SetCurrentPosition` Seeking (`m13_mf_seek_audio_app.exe`):**
   - Generated a 1-second, 24 fps, `320x240` H.264 Baseline (GOP=6) + 48 kHz stereo AAC MP4 (`sample_1s_24fps.mp4`, 70,613 bytes) with `ffmpeg`.
   - Baseline run caught a real bug: `IMFSourceReader::GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE, MF_PD_DURATION, ...)` returned `0xC00D36B3` (`MF_E_INVALIDSTREAMNUMBER`). `mf_sr_get_presentation_attribute_impl` only checked `MF_SOURCE_READER_ALL_STREAMS` (`0xFFFFFFFE`) and did not recognize `MF_SOURCE_READER_MEDIASOURCE` (`0xFFFFFFFF`).
   - All other Media Foundation checks passed on the first run: native/current media types for both streams, RGB32 video decoding (`307,200` bytes with non-black pixels), PCM audio decoding (`4,096` bytes with non-zero samples), and `SetCurrentPosition(500 ms)` seeking video to `ts=5000000` (500.0 ms) and audio to `ts=4906666` (490.7 ms), with `hle_errors=0` and `live_com_leaked=0`.

## Fix

- Added `pub const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFF_FFFF;` in `crates/al-hle/src/mfplat_com.rs` (matching `mfreadwrite.h`).
- Updated `mf_sr_get_presentation_attribute_impl` to return `sr.container_duration_100ns()` for both `MF_SOURCE_READER_ALL_STREAMS` and `MF_SOURCE_READER_MEDIASOURCE`.
- Extended the existing headless MP4 `IMFSourceReader` unit test in `crates/al-hle/src/mfplat_com.rs` to assert `GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE, MF_PD_DURATION, ...)` returns `S_OK`, `VT_UI8`, and the exact container duration (`1_000_000` 100ns units).

## Verification

- Rebuilt `al-run` in WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl`) and re-ran `m13_mf_seek_audio_app.exe`: **15/15 PASS**, `dur_100ns=10000000 (1000.0 ms)`, `hle_errors=0`, `live_com_leaked=0`.
- WSL checks: `cargo fmt --all -- --check`, `cargo clippy -p al-hle -p al-runtime --tests -j 2 -- -D warnings`, `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates`, `cargo test -p al-hle --lib -q`.
- Windows checks: `xtask policy` and `xtask devlog-check` via `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu`.
