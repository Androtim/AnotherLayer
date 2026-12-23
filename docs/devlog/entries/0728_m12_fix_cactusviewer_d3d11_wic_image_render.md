# Entry #728: M12 Fix CactusViewer v2.3.0 Image Quad Rendering (`ClearUnorderedAccessViewFloat`/`Uint`)

**Date:** 2026-12-23
**Branch:** `entry728-m12-fix-cactusviewer-d3d11-wic-image-render`
**Milestone:** M12 (App Compatibility)

## Summary

Fixed the root cause behind unmodified `CactusViewer v2.3.0` (C++ D3D11 + WIC image viewer) displaying a solid dark-blue square over loaded images under AnotherLayer on Linux (WSLg). WIC image decoding (`CopyPixels` -> `RGBA32`), `UpdateSubresource`, `GenerateMips`, and the main image shader (`ps_main`) were already working properly. The bug was that `ID3D11DeviceContext::ClearUnorderedAccessViewUint` (vtable slot 51) and `ID3D11DeviceContext::ClearUnorderedAccessViewFloat` (vtable slot 52) were unimplemented no-op stubs in `crates/al-hle/src/d3d11_com.rs`.

## Root Cause

- After loading and uploading an image into `image_texture` (`t0`), CactusViewer creates two `BindFlags = SRV | UAV` paint overlay textures (`paint_canvas_texture`, `t2`) with `pInitialData = NULL` and clears them to transparent black (`[0.0, 0.0, 0.0, 0.0]`) using `ID3D11DeviceContext::ClearUnorderedAccessViewFloat`.
- Every frame, after `ps_main` draws the loaded image quad, `ps_paint` draws those two paint overlay textures on top of the image and discards pixels where `color_paint.a < 0.001f`.
- Because vtable slots 51 and 52 were mapped to the silent no-op stub `s_vd()`, the UAV clears were dropped. The paint overlay textures remained uninitialized in recycled Vulkan memory with non-zero alpha (`alpha = 1.0`), so `ps_paint` did not discard and completely covered the `256x256` image quad with solid dark-blue pixels (and stamped recycled mipmap scratch memory over the top half of smaller `32x32` images).

## What Was Fixed

- Implemented `ctx_clear_uav_bits_impl`, `ctx_clear_uav_uint_impl`, and `ctx_clear_uav_float_impl` in `crates/al-hle/src/d3d11_com.rs`, wired to `VTBL_DEVICE_CONTEXT1[51]` (`ClearUnorderedAccessViewUint`) and `VTBL_DEVICE_CONTEXT1[52]` (`ClearUnorderedAccessViewFloat`):
  - Validates COM object and value pointers safely, honors predication, and supports both immediate and deferred device contexts.
  - Emits `D3d12ExecCommand::FillBuffer` for Buffer UAVs (respecting `FirstElement`, `NumElements`, raw/structured stride, and repeat pattern) and `D3d12ExecCommand::ClearTextureRegion` for 1D, 1DArray, 2D, 2DArray, and 3D Texture UAVs (converting float clear values via `f32::to_bits()` to match `VkClearColorValue`).
  - Updates `clone_and_remap_command` to remap `dst_id` for `ClearTextureRegion` and `FillBuffer` in deferred command lists.
- Added unit test `entry728_clear_uav_float_and_uint_emit_clear_texture_region_and_fill_buffer` in `crates/al-hle/src/d3d11_com.rs` covering vtable wiring, 2D and 2DArray float clears, Buffer uint clears, `gpu_dirty` tracking, and null-pointer safety.

## Live Visual Verification (`CactusViewer.exe v2.3.0`, WSLg + llvmpipe)

All captures were inspected visually and stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w116_728/`:

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Visual Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `CactusViewer.exe pattern_256.png` (`256x256`, `--max-frames 3`) | `0` | `6,646` / `0` | `0` | `962.07 ms` | Full color gradient checkerboard and central 3D sphere visibly rendered over checkerboard window and status bar (`sha256=092b2a3ec95ce35f4903ed5af1cbaa6ae115775ec8fde348f92fe59e582bc90a`) |
| `CactusViewer.exe quad_256.png` (`256x256`, `--max-frames 3`) | `0` | `6,645` / `0` | `0` | `960.67 ms` | Distinct red, green, blue, and yellow quadrants rendered cleanly (`sha256=5c697a0f70f517818a9af8b5de68a60470d79dd10534dc6f4d963c72037a7246`) |
| `CactusViewer.exe quad_32.png` (`32x32`, `--max-frames 3`) | `0` | `6,645` / `0` | `0` | `970.76 ms` | Distinct red, green, blue, and yellow quadrants rendered cleanly with zero recycled-memory artifacts (`sha256=ffa6f9df278b57da6d054855f86a5a73f1fb5631ba550117a3f744004e010469`) |

## Verification

- `crates/al-hle/src/d3d11_com.rs` size stays well under the 950 KiB cap (`~564 KiB`).
- `cargo fmt --all -- --check`: passed.
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-hle -j 2 --lib d3d11_com`: passed.
  - `cargo test -p al-hle -j 2 --lib wic_com`: passed.
- Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-728`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-728`: passed.
