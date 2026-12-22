# Entry 630: M14/M15 `al-rhi` Live Dual-Adapter E2E for Compute Mip-Chain Downsample, Non-POT Row Pitch, and Depth Clamp / Dual-Source Blending

## Summary

Added a live dual-adapter GPU integration test suite in [`crates/al-rhi/tests/entry630_mipgen_nonpot_depthclamp_dualsrc.rs`](../../../crates/al-rhi/tests/entry630_mipgen_nonpot_depthclamp_dualsrc.rs) exercising three D3D12-to-Vulkan hardware paths on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe`, LLVM 21.1.8). All three paths passed without any code changes to `crates/al-rhi/src/`, with zero resource or slab leaks on teardown.

## What Was Verified

1. **Compute `RWTexture2D` 4-Level Mip-Chain Downsample (`32x32 -> 16x16 -> 8x8 -> 4x4`) with Per-Subresource Barriers**
   - Uploaded a 4-quadrant checkerboard image (`255` and `127` alternating values) into mip `0` of a `32x32` `R8G8B8A8_UNORM` texture with `4` mip levels.
   - Ran three compute box-filter passes reading mip `i` as a single-mip SRV and writing mip `i + 1` as a storage image UAV, issuing explicit per-subresource enhanced barriers before each pass and transitioning all four mips to `SHADER_RESOURCE` afterward.
   - Sampled all four mip levels in one graphics pass via `SampleLevel` into the four quadrants of a `64x64` target. Confirmed mip `0` preserved the checkerboard and mips `1`, `2`, and `3` produced exact averaged RGB values (`TL=[191, 0, 0, 255]`, `TR=[0, 191, 0, 255]`, `BL=[0, 0, 191, 255]`, `BR=[191, 191, 0, 255]`) on both adapters.

2. **Non-Power-of-Two Odd-Width (`37x23`) Row-Pitch Upload and Readback (`RGBA8_UNORM` and `R16G16B16A16_FLOAT`)**
   - Uploaded unique per-pixel `(x, y)` patterns using `256`-byte-aligned `RowPitch` (`256` bytes for `37x4=148`-byte `RGBA8_UNORM` rows, `512` bytes for `37x8=296`-byte `R16G16B16A16_FLOAT` rows) with sentinel padding bytes in the trailing alignment region.
   - Executed GPU texture-to-texture copies for both formats plus a fullscreen `Load` render pass blit for `RGBA8_UNORM`, then read back with strided `RowPitch`.
   - Verified every one of all `37 * 23 = 851` pixels matched byte-for-byte with zero row skew on both adapters (`851/851` copy + `851/851` RT blit for `RGBA8_UNORM`, `851/851` copy for `R16G16B16A16_FLOAT`).

3. **`DepthClipEnable = false` (Hardware Depth Clamping on `z > 1.0`) and Dual-Source Blending (`SRC1_COLOR` / `INV_SRC1_COLOR`)**
   - Drew two scissored halves at `z = 1.5` against a `D32_FLOAT` depth buffer cleared to `1.0` with `LESS_EQUAL`. Confirmed the left half with `depth_clamp_enable = false` (`DepthClipEnable = true`) was clipped (`[16, 20, 28, 255]`) and the right half with `depth_clamp_enable = true` (`DepthClipEnable = false`) clamped to `z = 1.0` and rendered solid green (`[0, 255, 0, 255]`) on both adapters.
   - Rendered two scissored halves with a pixel shader outputting `SV_Target0 = [0.50, 0.20, 0.10, 1.00]` and `SV_Target1 = [0.25, 0.50, 0.75, 0.80]` onto a target cleared to `[0.40, 0.60, 0.80, 1.00]`. Verified per-channel blend math on both adapters:
     - `ONE + INV_SRC1_COLOR`: `[203, 128, 76, 255]` (RTX 4060 Ti), `[204, 127, 77, 255]` (Lavapipe).
     - `SRC1_COLOR + INV_SRC1_COLOR`: `[108, 102, 70, 255]` (both adapters).

## Test Results

- **NVIDIA GeForce RTX 4060 Ti** (`D:\AnotherLayer-cache\target-gpu-slot4`):
  - `cargo test -p al-rhi --test entry630_mipgen_nonpot_depthclamp_dualsrc -- --nocapture`: `3 passed; 0 failed` (`0.74s`, `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0` on every test).
  - `cargo test -p al-rhi --lib -q`: `303 passed; 0 failed` (`60.56s`).
- **WSL Lavapipe** (`/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: clean.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed with `0` warnings.
  - `cargo test -p al-rhi --test entry630_mipgen_nonpot_depthclamp_dualsrc -- --nocapture`: `3 passed; 0 failed` (`0.37s`, zero teardown leaks).
  - `cargo test -p al-rhi --lib -q`: `357 passed; 0 failed; 1 ignored` (`5.45s`).
  - `cargo run -p xtask -- policy`: PASS (`1222` files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (`48` progress/trace files validated).
