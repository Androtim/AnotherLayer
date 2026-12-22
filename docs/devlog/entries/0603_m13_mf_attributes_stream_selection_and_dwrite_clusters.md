# Entry 0603: M13 Media Foundation `IMFAttributes` / Stream Selection & DirectWrite Range Queries

Date: 2026-12-22
Branch: `entry603-m13-mf-attributes-stream-selection-and-dwrite-clusters` (base `961cb12`)

## Summary

Built two standalone Win64 C++ test apps under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w85_603/` to test Media Foundation attribute stores, stream selection, and flush behavior alongside DirectWrite layout range queries, cluster metrics, and overhang metrics. Found and fixed a real bug in DirectWrite's `GetFontSize` and `GetFontStretch` range reporting, where both methods returned the rest of the entire string instead of the uniform styled run.

What changed:
1. **DirectWrite contiguous range query fix (`crates/al-hle/src/dwrite_com.rs`):**
   - `dw_tl_get_size_impl` and `dw_tl_get_stretch_impl` previously called `write_optional_range`, which always reported `{start_position: pos, length: text_len - pos}` regardless of style boundaries.
   - Updated both to use `TextLayoutState::contiguous_override_range` (matching `GetFontWeight`, `GetFontStyle`, `GetUnderline`, and `GetStrikethrough`), using `.to_bits()` for font size comparison so uniform runs stop cleanly at the next size change (and handle `NaN` safely).
   - Added unit test `entry603_layout_range_queries_clusters_and_overhang` holding `lock_global_os_ext_for_test()` to verify exact ranges, cluster flags/widths, finite overhang metrics, and zero leaked COM objects.
2. **Media Foundation `IMFAttributes`, `SetStreamSelection`, and `Flush` verification (`crates/al-hle/src/mfplat_com.rs`):**
   - No code changes were needed in `mfplat_com.rs`: the Win64 test app verified `MFCreateAttributes`, typed setters/getters (`UINT32`, `UINT64`, `GUID`, `String` + length), `GetCount`, `DeleteItem`, `DeleteAllItems`, `Release`, audio-only and video-only `SetStreamSelection`/`GetStreamSelection` filtering over `MF_SOURCE_READER_ANY_STREAM`, `Flush(MF_SOURCE_READER_ALL_STREAMS)` + `SetCurrentPosition(0)`, and `MF_E_INVALIDREQUEST` (`0xc00d36b2`) when reading a deselected stream directly.

## Strict File Disjointness

Only touched:
- `crates/al-hle/src/dwrite_com.rs`
- `docs/devlog/entries/0603_m13_mf_attributes_stream_selection_and_dwrite_clusters.md`

Did not touch `uv_ext.rs`, `vfs.rs`, `d3d11_com.rs`, `d3d12_com.rs`, `audio_wasapi.rs`, `xaudio2_com.rs`, `crates/al-runtime/`, `crates/al-rhi/`, `crates/al-shader/`, `crates/al-loader/`, `Cargo.toml`, or `Cargo.lock`.

## Verification Results

- **WSL test apps** (`/mnt/d/AnotherLayer-cache/wsl-test-apps/w85_603/`, built with Zig 0.15.2, run via `/mnt/d/AnotherLayer-cache/target-wsl-slot3/debug/al-run`):
  - `m13_mf_streams_attrs_app.exe`: **24 passed, 0 failed**, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0` (48 audio-only samples with `non_audio=0`; 24 video-only samples after `Flush` + seek to 0 with `non_video=0`).
  - `m13_dwrite_clusters_ranges_app.exe`:
    - Baseline before fix: **21 passed, 1 failed** (`GetFontSize(0)` returned `range={0,18}` instead of `{0,13}`).
    - After fix: **22 passed, 0 failed**, `exit_code=0`, `hle_errors=0`, `live_com_leaked=0`, `unresolved=0` (`GetFontSize(0)` returned `sz=16.0 range={0,13}`, `GetClusterMetrics` returned `actual=18` with whitespace at 5 and newline at 12, `GetOverhangMetrics` returned finite values).
- **WSL unit tests & static checks** (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo fmt --all`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib -q`: **1057 passed; 0 failed; 1 ignored** (11.91s).
  - `xtask policy`: **PASS (1181 files scanned)**.
  - `xtask devlog-check`: **PASS (48 progress/trace files validated)**.
