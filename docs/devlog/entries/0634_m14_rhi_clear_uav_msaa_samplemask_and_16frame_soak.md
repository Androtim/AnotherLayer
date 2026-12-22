# Entry 0634: M14/M15 `al-rhi` Live Dual-Adapter GPU Verification (UAV Clear, 4x MSAA SampleMask & AlphaToCoverage, 16-Frame Ring Soak)

- Date: 2026-12-22
- Branch: `entry634-m14-rhi-clear-uav-msaa-samplemask-and-16frame-soak`
- Crates touched: `crates/al-rhi/` (outside `wsi_presenter.rs`, `window*`, `keyboard*`)
- External crates added: `0`
- Issue advanced: `#84`

## Summary

Added `pSampleMask` support to `D3d12ExecGraphicsPsoExt` and verified three core GPU paths end-to-end on both NVIDIA GeForce RTX 4060 Ti and WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`).

## Real Gap Fixed

`D3d12VkExecutor` previously left `VkPipelineMultisampleStateCreateInfo::p_sample_mask` hardcoded to `ptr::null()`, so D3D12 `SampleMask` could not be forwarded to Vulkan pipelines. Added an optional `sample_mask: Option<u32>` field to `D3d12ExecGraphicsPsoExt` (preserving the existing `D3d12ExecGraphicsPsoSpec` layout) with:

- `D3d12ExecGraphicsPsoExt::with_sample_mask(u32)` in `crates/al-rhi/src/d3d12_vk_exec/types.rs`
- `D3d12VkExecutor::set_graphics_pso_sample_mask(pso_id, Option<u32>)` in `crates/al-rhi/src/d3d12_vk_exec/mod.rs`
- `p_sample_mask` wiring and prewarm cache key inclusion in `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`

## New Dual-Adapter Test

`crates/al-rhi/tests/entry634_clear_uav_msaa_mask_and_soak.rs` verifies:

1. **UAV Clear (`FillBuffer` and `ClearTextureRegion`) + Compute Subset Overwrite:**
   - Clears a 1024-byte `RWByteAddressBuffer` to `0x11223344`, overwrites elements `64..128` with `0xAABB0000 | idx` in compute, and verifies all 256 `u32` elements.
   - Clears `32x32` `RGBA8_UNORM` and `R16G16B16A16_FLOAT` `RWTexture2D` targets to `[0.25, 0.5, 0.75, 1.0]`, overwrites the inner `[8..24, 8..24)` region to `[1.0, 0.0, 0.25, 1.0]`, and verifies every pixel on readback.
2. **4x MSAA `SampleMask` (`0x5`) & `AlphaToCoverageEnable` (`alpha = 0.5`) + `ResolveSubresource`:**
   - Clears a `64x64` 4x MSAA `RGBA8_UNORM` target to black (`[0, 0, 0, 255]`).
   - Draws a white quad with `SampleMask = 0x5` (2 of 4 samples) on the left half and `AlphaToCoverageEnable = true` (`alpha = 0.5`) on the right half.
   - Resolves to single-sample and verifies half-coverage brightness on both halves.
3. **16-Frame Continuous Multi-Submit Ring Soak:**
   - Executes 16 consecutive frames with per-frame transient CBV upload updates, a compute marker write, a graphics color-ramp pass, fence retirement, and readback verification.
   - Confirms exact marker and color values on every frame, constant `tracked_allocated_bytes()` (`13056`), and zero leaked slabs or bytes on teardown.

## Verification Results

### Windows RTX 4060 Ti (`vendor=0x10de device=0x2803`)
- `cargo test -p al-rhi --test entry634_clear_uav_msaa_mask_and_soak`: `3 passed; 0 failed` (0.94s)
  - `clear_uav`: `buf=256 u32s, tex8=32x32, tex16f=32x32`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `msaa4x`: `left(sample_mask=0x5)=[127, 127, 127, 255]`, `right(a2c alpha=0.5)=[127, 127, 127, 191]`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `ring_soak_16`: `16 frames verified, steady_tracked_bytes=13056`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
- `cargo test -p al-rhi --lib -q`: `303 passed; 0 failed` (58.66s)

### WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)
- `cargo fmt --all -- --check`: PASS
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: PASS (0 warnings)
- `cargo test -p al-rhi --test entry634_clear_uav_msaa_mask_and_soak`: `3 passed; 0 failed` (0.52s)
  - `clear_uav`: `buf=256 u32s, tex8=32x32, tex16f=32x32`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `msaa4x`: `left(sample_mask=0x5)=[128, 128, 128, 255]`, `right(a2c alpha=0.5)=[128, 128, 128, 192]`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
  - `ring_soak_16`: `16 frames verified, steady_tracked_bytes=13056`, teardown `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`
- `cargo test -p al-rhi --lib -q`: `357 passed; 0 failed; 1 ignored` (9.58s)
- `cargo run -p xtask -- policy`: PASS (1227 files scanned)
- `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated)
