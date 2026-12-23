# Entry #771: M14 `al-rhi` Dual-Adapter 3-Queue Timeline Sync, Dynamic TLAS PS RayQuery Shadows, and MRT Masks

**Date:** 2026-12-23
**Branch:** `entry771-m14-rhi-3queue-tlas-update-ps-rayquery-mrt-masks`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry771_3queue_tlas_update_ps_rayquery_and_mrt_masks.rs` to verify three major AAA D3D12-on-Vulkan rendering workflows end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **3-Queue Async DMA Copy -> Compute -> Graphics Split-Timeline Pipeline:**
   - Runs 4 pipelined waves targeting the 4 quadrants of a `64x64` `R8G8B8A8_UNORM` render target across all three Vulkan queue families (`Copy`, `Compute`, and `Direct`), synchronized strictly through monotonic timeline fences (`FENCE_COPY_TO_CMP`, `FENCE_CMP_TO_GFX`, `FENCE_GFX_DONE`).
   - For each wave, the Copy queue uploads raw unit-quad vertex/color buffers and per-wave transform parameters via `CopyBufferRegion`; the Async Compute queue transforms the vertices into quadrant clip-space vertex buffers (`XFORM_VB`) and synthesizes a `16x16` procedural 2D checkerboard/gradient texture (`PROC_TEX`); and the Direct Graphics queue binds the compute-transformed vertex buffer and procedural texture, draws the transformed geometry, and verifies all `4096/4096` pixels bit-exact with zero synchronization hazards.
2. **Dynamic TLAS Update Across Frames + Pixel-Shader Inline `RayQuery` Hard Shadows:**
   - Builds two triangle BLASes (a floor receiver quad at `z = 0` and a 3D occluder unit box) plus an updatable TLAS (`ALLOW_UPDATE | PREFER_FAST_TRACE`) sized via `query_rt_as_prebuild_info_geoms_with_flags`.
   - Frame 0 positions the occluder box over the left half of the floor (`x=[4..28), y=[8..56), z=[0.5..1.0]`) and renders the floor with a `ps_6_5` pixel shader shooting inline `RayQuery` shadow rays toward `+Z` (`1152` shadowed pixels, `2944` lit pixels).
   - Frame 1 updates the TLAS in place (`PERFORM_UPDATE`) moving the occluder box to the right half (`x=[36..60), y=[8..56), z=[0.5..1.0]`), re-renders with the same pixel shader, and verifies the exact `4096/4096` pixel flip (left lit, right shadowed) with zero leaked acceleration structures or scratch buffers.
3. **Large Dynamic CBV Ring (> 64 KiB Offsets, 256B Aligned) + `OMSetBlendFactor` + Independent Per-RT Color Write Masks (4 MRTs) + Partial-Rect Depth/Stencil Clears:**
   - Allocates a 128 KiB (`512 x 256B`) upload CBV ring, populates slots at offsets `0`, `65_536` (64 KiB), `98_304` (96 KiB), and `130_816` (127.75 KiB) with unique per-MRT colors, and poisons all unused slots to catch any offset wrapping or truncation.
   - Pre-fills 4 `64x64` `R8G8B8A8_UNORM` MRTs with distinct sentinel colors, full-clears `D24_UNORM_S8_UINT` to `(depth = 0.25, stencil = 0x11)`, and issues a partial-rect `ClearDsv` on 4 inner boxes (`24x24` each) to `(depth = 0.90, stencil = 0x5A)`.
   - Draws 4 quadrants with `depth_func = LESS` (`z = 0.5`), `stencil_func = EQUAL` (`ref = 0x5A`), `BLEND_FACTOR` / `INV_BLEND_FACTOR` blending, and independent per-RT write masks (`RT0 = R`, `RT1 = G`, `RT2 = B`, `RT3 = A`), verifying all `16_384/16_384` pixels (`9216` blended inside the partial DSV rects, `7168` untouched sentinels outside, `65_536` channels) bit-exact.

No extra `al-rhi` source changes were needed: all three pipelines, cross-queue timeline sync, pixel-shader inline `RayQuery` descriptor binding, in-place TLAS updates, large-offset dynamic CBV ring bindings, independent per-RT write masks, and partial-rect DSV clears worked cleanly out of the box on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry771_3queue_tlas_update_ps_rayquery_and_mrt_masks.rs`
- `docs/devlog/entries/0771_m14_rhi_3queue_tlas_update_ps_rayquery_mrt_masks.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry771_3queue_async_dma_compute_graphics_split_timeline_gpu_e2e` | PASS (`4 waves Copy->Compute->Direct, 4096/4096 bit-exact pixels`) | PASS (`4 waves Copy->Compute->Direct, 4096/4096 bit-exact pixels`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry771_dynamic_tlas_update_ps_rayquery_hard_shadows_gpu_e2e` | PASS (`frame0(shadow=1152, lit=2944) -> frame1_update(shadow=1152, lit=2944)`) | PASS (`frame0(shadow=1152, lit=2944) -> frame1_update(shadow=1152, lit=2944)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry771_large_cbv_ring_blend_factor_mrt4_write_masks_and_rect_dsv_clear_gpu_e2e` | PASS (`offsets=[0, 65536, 98304, 130816], 16384/16384 pixels (9216 blended, 7168 masked-preserved) bit-exact`) | PASS (`offsets=[0, 65536, 98304, 130816], 16384/16384 pixels (9216 blended, 7168 masked-preserved) bit-exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry771_3queue_tlas_update_ps_rayquery_and_mrt_masks -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry771_3queue_tlas_update_ps_rayquery_and_mrt_masks -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.96s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-771`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-771`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry771_3queue_tlas_update_ps_rayquery_and_mrt_masks -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry771_3queue_tlas_update_ps_rayquery_and_mrt_masks -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.55s`).
