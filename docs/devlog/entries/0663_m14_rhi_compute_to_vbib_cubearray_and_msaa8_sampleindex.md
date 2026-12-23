# Entry #663: M14 `al-rhi` Dual-Adapter Verification for Compute-to-Graphics VB/IB Barriers, `TextureCubeArray` 12-Face Sampling, and 8x MSAA `SV_SampleIndex` Resolve

## Summary

Added `crates/al-rhi/tests/entry663_compute_vbib_cubearray_and_msaa8_sampleindex.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI `crates/al-rhi/src/` bugs were uncovered; all three tests passed on first execution on both adapters with exact pixel and sample checks and zero leaks:

1. **Compute-to-Graphics Dynamic Vertex/Index Buffer Generation (`EnhancedBarriers`):** Allocates device-local VB (`512` bytes, `16` vertices of `float4 pos; float4 color;`) and IB (`96` bytes, `24` `uint32` indices), seeds both with sentinel garbage via `FillBuffer`, runs a compute shader to generate 4 axis-aligned quads with scrambled vertex slot order so the index buffer is strictly required, transitions both buffers with `EnhancedBarriers` (`COMPUTE_SHADING / UNORDERED_ACCESS` -> `VERTEX_SHADING / VERTEX_BUFFER` and `INDEX_INPUT / INDEX_BUFFER`), binds them via `SetVertexBuffers` + `SetIndexBuffer`, and draws indexed geometry. Runs a second cycle with reverse WAR enhanced barriers (`VB/IB -> UAV`), rewrites colors in place, omits quad 2 through the index buffer, transitions back (`UAV -> VB/IB`), and redraws. Verifies all `4096` pixels in each phase (`8192` total) match exactly (`vk_barriers=12` on both adapters), with zero leaks on teardown.
2. **`TextureCubeArray` (2 cubes = 12 faces) Sampling:** Uploads 12 distinct RGBA8 faces into a 12-slice `16x16` `Texture2DArray`, binds it as `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY`, samples all 12 `(cube_index, face)` directions (`cube_index = 0, 1`, `+-X/+-Y/+-Z`) into a `96x32` (`6x2` grid of `16x16` tiles) render target using both `SampleLevel` (top half of each tile) and `SampleGrad` (bottom half), and verifies every single one of the `3072` pixels matches its exact face color, with zero leaks on teardown.
3. **8x MSAA + Per-Sample `SV_SampleIndex` Shading and Resolve:** Selects the highest adapter-supported color sample count `>= 4x` (`color_samples=0xf` -> `8x` on RTX 4060 Ti, `color_samples=0xd` -> `8x` on Lavapipe), verifies `sampleRateShading` plus SPIR-V `Capability SampleRateShading` and `BuiltIn SampleId`, shades each of the 8 samples with a distinct RGBA8 color whose exact integer average is `[140, 100, 80, 255]`, resolves to a single-sample `32x32` target via `ResolveSubresource`, verifies every resolved pixel matches `[140, 100, 80, 255]` (`max_diff=0` on both adapters) and does not collapse to any single sample color, and verifies all `8192` individual samples via compute `Texture2DMS.Load` + `GetDimensions`, with zero leaks on teardown.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry663_compute_vbib_cubearray_and_msaa8_sampleindex -- --nocapture`: 3 passed, 0 failed (1.19s); `chosen_samples=8`, `resolved_px0=[140, 100, 80, 255]` (`max_diff=0`), `vk_barriers=12`, and `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all tests.
  - `cargo test -p al-rhi --lib -q`: 304 passed, 0 failed (57.31s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed (after running `rustfmt --edition 2021` on the new test file).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry663_compute_vbib_cubearray_and_msaa8_sampleindex -- --nocapture`: 3 passed, 0 failed (1.40s); `chosen_samples=8`, `resolved_px0=[140, 100, 80, 255]` (`max_diff=0`), `vk_barriers=12`, and zero leaks on all tests.
  - `xtask policy`: PASS (1269 files scanned).
  - `xtask devlog-check`: PASS (verified after adding this entry).
