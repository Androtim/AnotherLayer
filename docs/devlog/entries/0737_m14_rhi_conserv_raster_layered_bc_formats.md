# Entry #737: M14 `al-rhi` Dual-Adapter Conservative Rasterization, MSAA AlphaToCoverage/SampleMask, Layered + Multi-Viewport Rendering, and BC1/BC3/BC4/BC5/BC6H Sub-Box Copy + Sampling

**Date:** 2026-12-23
**Branch:** `entry737-m14-rhi-conserv-raster-layered-bc-formats`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry737_conserv_raster_layered_and_bc_formats.rs` verifying three D3D12-to-Vulkan execution paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed on both adapters with zero teardown leaks and no defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry737_conservative_raster_and_msaa_alpha_to_coverage_sample_mask`:**
   - **Conservative Rasterization (`OVERESTIMATE` vs `OFF`):** Rendered 4 sub-pixel micro-triangles inside pixel corners `[px + 0.10, px + 0.30] x [py + 0.10, py + 0.30]` missing all pixel centers. With `OFF`, `covered_off = 0` on both adapters. With `OVERESTIMATE` (gated on `supports_conservative_rasterization()`), RTX 4060 Ti rasterized all 4 exact target pixels (`covered_on = 4`, color `[255, 64, 32, 255]`, untouched background `[0, 0, 0, 255]`), while Lavapipe (`conserv_raster = false`) cleanly gated the overestimate check.
   - **4x MSAA `AlphaToCoverageEnable`:** Rendered 4 vertical bands (`alpha = 0.0`, `0.5`, `1.0` white, `1.0` green) into a 4x MSAA `R8G8B8A8_UNORM` target and resolved to 1x. Verified `band0_lit = 0/1024`, `band1_avg_r = 127.00` (RTX 4060 Ti) / `128.00` (Lavapipe), `band2_exact = 1024/1024`, and `band3_exact = 1024/1024`.
   - **4x MSAA Explicit `SampleMask`:** Rendered 4 bands with `sample_mask = 0x1` (`[64, 0, 0, 255]`), `0x3` (`[0, 128, 0, 255]`), `0x7` (`[0, 0, 191, 255]`), and disjoint masks `0x5` (red) + `0xA` (blue) composing to `[128, 0, 128, 255]`. Verified all `4 x 1024 = 4096` resolved pixels on both adapters.
2. **`entry737_layered_rt_array_index_and_multi_viewport_index`:**
   - **Layered `SV_RenderTargetArrayIndex`:** Used a `gs_5_0` geometry shader to emit 6 fullscreen triangles into a `32x32x6` `Texture2DArray` in a single `DrawInstanced(6, 1, 0, 0)` call. Verified all `6 x 1024 = 6144` pixels matched the 6 distinct per-slice colors on both adapters.
   - **Multi-Viewport `SV_ViewportArrayIndex`:** Used a `gs_5_0` geometry shader to route 4 fullscreen triangles to 4 quadrant viewports and matching scissor rectangles on a `64x64` render target in a single `DrawInstanced(4, 1, 0, 0)` call. Verified all `4 x 1024 = 4096` pixels matched the 4 distinct quadrant colors on both adapters.
3. **`entry737_bc1_bc3_bc4_bc5_bc6h_subbox_copy_and_sampling`:**
   - Uploaded pre-encoded 4x4 blocks for `BC1_UNORM` (including 1-bit transparent block), `BC3_UNORM`, `BC4_UNORM`, `BC5_UNORM`, and `BC6H_UF16` (Mode 11 HDR values `g = 3.936`, `b = 9.430`) into `8x8` textures.
   - Performed a 4x4-aligned sub-box `CopyBufferToTexture` update at `(4, 0)` and a 4x4-aligned sub-box `CopyTextureToTextureRegion` copy from a `4x4` staging BC texture at `(4, 4)` for every format.
   - Sampled each BC texture in a `ps_5_0` pixel shader via `SampleLevel` into `R8G8B8A8_UNORM` (BC1/BC3/BC4/BC5) and `R16G16B16A16_FLOAT` (BC6H) render targets, verifying all `5 x 256 = 1280` decoded texels exact on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry737_conserv_raster_layered_and_bc_formats.rs`
- `docs/devlog/entries/0737_m14_rhi_conserv_raster_layered_bc_formats.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry737_conservative_raster_and_msaa_alpha_to_coverage_sample_mask` | PASS (`conserv_raster=true`, `off=0 on=4`, A2C `127.00`, `4x1024` SampleMask) | PASS (`conserv_raster=false`, `off=0`, A2C `128.00`, `4x1024` SampleMask) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry737_layered_rt_array_index_and_multi_viewport_index` | PASS (`6x1024` slices + `4x1024` viewports in 1 draw each) | PASS (`6x1024` slices + `4x1024` viewports in 1 draw each) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry737_bc1_bc3_bc4_bc5_bc6h_subbox_copy_and_sampling` | PASS (`5x256` decoded texels, BC6H HDR `g=3.936 b=9.430`) | PASS (`5x256` decoded texels, BC6H HDR `g=3.936 b=9.430`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry737_conserv_raster_layered_and_bc_formats -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry737_conserv_raster_layered_and_bc_formats -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-737`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-737`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry737_conserv_raster_layered_and_bc_formats -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry737_conserv_raster_layered_and_bc_formats -- --nocapture --test-threads=1`: 3 passed, 0 failed.
