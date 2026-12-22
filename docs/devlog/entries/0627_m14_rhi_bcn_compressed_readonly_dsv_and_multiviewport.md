# Entry 627: M14/M15 `al-rhi` Live Dual-Adapter E2E for BCn Compressed Textures, Simultaneous Read-Only Depth DSV + SRV, and 4-Viewport `SV_ViewportArrayIndex`

## Summary

Added a live dual-adapter GPU integration test suite in [`crates/al-rhi/tests/entry627_bcn_readonly_dsv_multiviewport.rs`](../../../crates/al-rhi/tests/entry627_bcn_readonly_dsv_multiviewport.rs) exercising three D3D12-to-Vulkan hardware paths on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe`, LLVM 21.1.8). All three paths worked without any code changes to `crates/al-rhi/src/`, with identical pixel results and zero resource or slab leaks on teardown.

## What Was Verified

1. **Hardware Block-Compressed Texture Sampling (`BC1_UNORM`, `BC3_UNORM`, `BC5_UNORM`, `BC7_UNORM`)**
   - Uploaded 2x2 grids of 4x4 compressed blocks (`8` bytes/block for BC1, `16` bytes/block for BC3, BC5, and BC7) with four distinct solid block colors per format via `CopyBufferToTexture` using D3D12 256-byte row-pitch alignment.
   - Sampled all four compressed textures in a single pixel shader pass across the four quadrants of a `64x64` `R8G8B8A8_UNORM` render target and read back the RGBA result.
   - Confirmed every block center matched its expected hardware-decompressed RGBA values within tolerance `2` on both adapters.

2. **Simultaneous Read-Only Depth DSV + Depth SRV (`DEPTH_READ | PIXEL_SHADER_RESOURCE`)**
   - Cleared an `R32_TYPELESS` / `D32_FLOAT` `64x64` depth buffer to `1.0` and drew a left-half occluder quad at `z = 0.25`.
   - Transitioned the depth buffer to `DEPTH_READ | PIXEL_SHADER_RESOURCE`, bound it simultaneously as a read-only DSV (`VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL`) and as an `R32_FLOAT` SRV, and drew a fullscreen quad at `z = 0.50` with depth write disabled.
   - Verified occluded pixels on the left half rejected the draw and kept the red sentinel (`12/12` samples), while passing pixels on the right half read `1.0` from the depth SRV and wrote green (`12/12` samples).

3. **Multi-Viewport Routing (`4` viewports + `4` scissor rects via `SV_ViewportArrayIndex`)**
   - Emitted four colored triangles in one `DrawInstanced` call through `vs_5_0`, `gs_5_0`, and `ps_5_0`, routing each triangle to viewports `0..3` covering the four `32x32` quadrants of a `64x64` render target.
   - Confirmed exact RGBA readback across all four quadrants (`red`, `green`, `blue`, `yellow`) with zero tolerance error.

## Test Results

- **NVIDIA GeForce RTX 4060 Ti** (`D:\AnotherLayer-cache\target-gpu-slot4`):
  - `cargo test -p al-rhi --test entry627_bcn_readonly_dsv_multiviewport`: `3 passed; 0 failed` (`2.23s`, `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0` on every test).
  - `cargo test -p al-rhi --lib -q`: `303 passed; 0 failed`.
- **WSL Lavapipe** (`/mnt/d/AnotherLayer-cache/target-wsl-slot4`):
  - `cargo fmt --all -- --check`: clean.
  - `cargo test -p al-rhi --test entry627_bcn_readonly_dsv_multiviewport`: `3 passed; 0 failed` (`1.13s`, identical results and zero teardown leaks).
  - `cargo test -p al-rhi --lib -q`: `357 passed; 0 failed; 1 ignored`.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed with `0` warnings.
