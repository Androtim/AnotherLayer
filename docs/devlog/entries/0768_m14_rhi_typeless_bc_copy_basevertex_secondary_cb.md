# Entry #768: M14 `al-rhi` Dual-Adapter Typeless Views, GPU BC3 Block Copy, Signed BaseVertex, and Secondary Bundle State Isolation

**Date:** 2026-12-23
**Branch:** `entry768-m14-rhi-typeless-bc-copy-basevertex-secondary-cb`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry768_typeless_bc_copy_basevertex_and_bundles.rs` along with two targeted Vulkan RHI plumbing fixes in `crates/al-rhi/src/d3d12_vk_exec/` (`VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` for typeless block-compressed images and spec-accurate compressed-vs-uncompressed extent scaling in `record_copy_image_region`). The suite verifies three major AAA D3D12-on-Vulkan rendering patterns end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Typeless Texture Format Reinterpretation + GPU-Generated BC3 Block Copy:**
   - `R32G32B32A32_TYPELESS` (`16x16`): A compute shader writes IEEE-754 float bit-patterns via `asuint` into an `RWTexture2D<uint4>` (`R32G32B32A32_UINT` UAV), and a pixel shader reads the exact same backing image as an `R32G32B32A32_FLOAT` SRV (`256/256` bit-exact pixels).
   - `R8G8B8A8_TYPELESS` (`32x32`): Renders 4 distinct quadrants through an `R8G8B8A8_UNORM` RTV (`SetRenderTargetFormatOverrides`), then binds the exact same backing image simultaneously as an `R8G8B8A8_UNORM_SRGB` SRV (hardware sRGB-to-linear decode) and an `R8G8B8A8_UINT` SRV (raw 8-bit integer codes) in one pixel shader (`1024/1024` exact pixels).
   - `R32_TYPELESS` (`32x32`, `is_depth = true`): Renders left (`z = 0.25`) and right (`z = 0.75`) halves through a `D32_FLOAT` DSV, then reads the same depth image back through an `R32_FLOAT` SRV (`SampleLevel` == `Load` across all `1024/1024` pixels).
   - **GPU-Generated BC3 Block Copy + Block-Texel View:** A compute shader writes `16x16` raw 128-bit BC3 blocks (4 color+alpha quadrants) into a `16x16` `R32G32B32A32_UINT` UAV image, copies directly into a `64x64` `BC3_TYPELESS` image (`CopyTextureToTexture`), exercises a reverse sub-region copy (`CopyTextureToTextureRegion` of the `32x32` bottom-right BC3 quadrant back into an `8x8` `R32G32B32A32_UINT` image, `64/64` exact blocks), samples the `BC3_TYPELESS` texture through a `BC3_UNORM` SRV (`4096/4096` exact RGB+Alpha pixels), and reads the raw 128-bit BC3 blocks directly from `BC3_TYPELESS` via an `R32G32B32A32_UINT` block-texel view SRV (`256/256` exact blocks).
2. **Signed `BaseVertexLocation` (Positive and Negative), `StartIndexLocation`, `StartInstanceLocation`, and GPU-Computed Counter-Driven `DrawIndexedIndirect`:**
   - Packs 4 quads into one shared vertex buffer (`16` vertices), one per-instance tint vertex buffer (slot 1, `8` entries), and one shared `R32_UINT` index buffer (`24` indices).
   - Draws Q0 with positive `BaseVertex = +4`, `StartIndex = 0`, `StartInstance = 1`, `InstanceCount = 2` (2 instanced stripes: `512` red + `512` orange pixels), Q1 with negative `BaseVertex = -100`, `StartIndex = 6`, `StartInstance = 3` (`1024` green pixels), Q2 with positive `BaseVertex = +12`, `StartIndex = 12`, `StartInstance = 5` (`1024` blue pixels), and Q3 via a compute-written `DrawIndexedIndirect` argument buffer (`vertexOffset = -200`, `firstIndex = 18`, `firstInstance = 6`) paired with a GPU-written count buffer (`count = 1`, clamping 3 magenta trap draws, `1024` cyan pixels).
3. **Reusable Secondary Command Buffer Bundle Replay + Dynamic State Isolation:**
   - Stamps 4 distinct stencil mask values (`0x11`, `0x22`, `0x33`, `0x44`) into 4 quadrant boxes of a `64x64` `D24_UNORM_S8_UINT` depth-stencil buffer.
   - Replays one reusable `ExecuteBundle` (indexed draw with `STENCIL_FUNC_EQUAL` and `BLEND_FACTOR` / `INV_BLEND_FACTOR` blending) 4 times in a single submission with distinct viewports, tighter scissors, stencil refs, and blend factors (`400` pixels per tile), followed by a primary center draw (`64` pixels) with fresh state (`StencilRef = 0x00`), proving zero cross-tile bleed (`2432` untouched background pixels) and clean primary state recovery after secondary replay.

### Plumbing Added in `al-rhi`

- **Block-texel view compatibility (`crates/al-rhi/src/d3d12_vk_exec/ffi.rs`, `memory.rs`):** Added `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` (`0x0000_0080`) on typeless block-compressed images (`BC*_TYPELESS`), allowed `get_or_create_srv_view_for_id` to create single-mip/single-layer uncompressed block-texel views (such as `R32G32B32A32_UINT` over `BC3_TYPELESS`), and added unit test coverage in `allow_uav_and_typeless_images_preserve_storage_and_mutable_bits`.
- **Cross-format BC copy extent scaling (`crates/al-rhi/src/d3d12_vk_exec/ffi.rs`, `submit.rs`):** Added `vk_format_is_bc` and updated `record_copy_image_region` to convert destination bounds into source texel units (`div_ceil(4)` for uncompressed-to-BC, `saturating_mul(4)` for BC-to-uncompressed) so `VkImageCopy::extent` is spec-accurate in both copy directions.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/ffi.rs`
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry768_typeless_bc_copy_basevertex_and_bundles.rs`
- `docs/devlog/entries/0768_m14_rhi_typeless_bc_copy_basevertex_secondary_cb.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry768_typeless_reinterpretation_and_gpu_bc3_block_copy` | PASS (`rgba32_uav_to_srv=256/256`, `rgba8_srgb_uint=1024/1024`, `r32_depth_srv=1024/1024`, `bc3_decode=4096/4096`, `bc3_rev_copy=64/64`, `bc3_block_view=256/256`) | PASS (`rgba32_uav_to_srv=256/256`, `rgba8_srgb_uint=1024/1024`, `r32_depth_srv=1024/1024`, `bc3_decode=4096/4096`, `bc3_rev_copy=64/64`, `bc3_block_view=256/256`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry768_signed_basevertex_start_offsets_and_indirect_count` | PASS (`q0_pos4_inst0=512`, `q0_pos4_inst1=512`, `q1_neg100=1024`, `q2_pos12=1024`, `q3_indirect_neg200=1024`) | PASS (`q0_pos4_inst0=512`, `q0_pos4_inst1=512`, `q1_neg100=1024`, `q2_pos12=1024`, `q3_indirect_neg200=1024`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry768_secondary_bundle_replay_and_dynamic_state_isolation` | PASS (`tiles=[400, 400, 400, 400]`, `center_primary_restore=64`, `bg_unbled=2432`) | PASS (`tiles=[400, 400, 400, 400]`, `center_primary_restore=64`, `bg_unbled=2432`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry768_typeless_bc_copy_basevertex_and_bundles -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --lib allow_uav_and_typeless_images_preserve_storage_and_mutable_bits -j 2 -- --nocapture`: 1 passed, 0 failed (`0.00s`).
  - `cargo test -p al-rhi --test entry768_typeless_bc_copy_basevertex_and_bundles -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.05s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-768`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-768`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry768_typeless_bc_copy_basevertex_and_bundles -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry768_typeless_bc_copy_basevertex_and_bundles -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.06s`).
