# Entry #472: Live RTX 4060 Ti + WSL Lavapipe E2E for RTV Format Matrix, UAV Subresource Ping-Pong, MSAA 2x/4x/8x, and DXR TLAS Instances

- Date: 2026-12-21
- Branch: `entry472-rhi-rtv-format-matrix-uav-pingpong-msaa248-tlas-masks-gpu-e2e` (base `b515758`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0472_rhi_rtv_format_matrix_uav_pingpong_msaa248_tlas_masks_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Added the 4-test live GPU E2E suite in [entry472_rtv_format_matrix_uav_pingpong_msaa248_tlas_masks_gpu_e2e.rs](../../../crates/al-rhi/tests/entry472_rtv_format_matrix_uav_pingpong_msaa248_tlas_masks_gpu_e2e.rs) and landed three genuine `crates/al-rhi/src` fixes uncovered while building and running the suite on NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe.

### `crates/al-rhi/src` Fixes

1. **Integer `ClearRtv` `VkClearColorValue` union selection** (`d3d12_vk_exec/ffi.rs`, `d3d12_vk_exec/submit.rs`): Split `vk_format_is_integer` into `vk_format_is_uint` and `vk_format_is_sint` and added `clear_color_value_for_vk_format`. Previously all 8 `ClearRtv` / `VkClearColorValue` sites wrote the `float32` union member unconditionally, corrupting clears on `UINT`/`SINT` color attachments (`R16_UINT`, `R16G16_SINT`, `R32_UINT`, `R32G32B32A32_UINT`).
2. **Wildcard UAV barrier support** (`d3d12_vk_exec/barriers.rs`, `d3d12_vk_exec/mod.rs`): `queue_legacy_barrier_into_batch` now emits a global `VkMemoryBarrier2` (forcing `SHADER_WRITE_BIT` in `src_access_mask` so coalescing never drops it) when `resource_id == 0` with `UNORDERED_ACCESS` bits set in `before` and `after`. `scan_uav_ids` skips sentinel `resource_id == 0` so it never enters `uav_image_ids`.
3. **MSAA framebuffer sample count capability fields** (`vulkan.rs`): Exposed `framebuffer_color_sample_counts` and `framebuffer_depth_sample_counts` on `VulkanAdapterInfo` from `VkPhysicalDeviceLimits` (with compile-time `offset_of!` assertions at offsets `672` and `676`) so tests and callers can gate 2x/4x/8x MSAA cleanly per adapter.

### 4-Test Live GPU E2E Suite

1. **`entry472_rtv_format_matrix_clear_render_readback_gpu_e2e`**: Cleared, scissor-rendered the left half (`x < 4`), and read back all 12 formats (`R8_UNORM`, `R8_SNORM`, `R8G8_UNORM`, `R16_FLOAT`, `R16_UINT`, `R16G16_SINT`, `R32_FLOAT`, `R32_UINT`, `R32G32_FLOAT`, `R32G32B32A32_UINT`, `B8G8R8A8_UNORM`, `B8G8R8A8_UNORM_SRGB`). Verified exact BGRA byte ordering, signed/unsigned integer clear and render exactness, half/full float precision, and sRGB encoding within 1 LSB on both adapters.
2. **`entry472_uav_subresource_barrier_pingpong_tex2darray_gpu_e2e`**: Drove an `8-mip x 4-slice` `R32_UINT` `Texture2DArray` through 16 alternating compute UAV write -> UAV barrier (alternating explicit resource and wildcard `resource_id = 0`) -> SRV checksum read -> `CopyTextureToTexture` rounds using mixed legacy and enhanced subresource barriers (`666` Vulkan barriers emitted). Verified all 64 per-round SRV checksums and every texel across all 32 subresources of both the main and copy textures on both adapters.
3. **`entry472_msaa_2x_4x_8x_sample_rate_resolve_gpu_e2e`**: Gated on `framebuffer_color_sample_counts`, `framebuffer_depth_sample_counts`, and `supported_depth_resolve_modes`, verified `SV_SampleIndex` sample-rate shading with `ResolveSubresource` and `ResolveSubresourceRegion` across `R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, and `D32_FLOAT` (`Min`, `Max`, `SampleZero`). Verified 2x, 4x, and 8x on RTX 4060 Ti (`0xf`) and 4x and 8x on WSL Lavapipe (`0xd`, skipping unsupported 2x cleanly).
4. **`entry472_dxr_tlas_transforms_masks_hitgroups_flags_gpu_e2e`**: Built a non-opaque triangle BLAS and 7-instance TLAS with 3x4 scale/rotation/translation matrices, distinct `InstanceMask` values, `InstanceContributionToHitGroupIndex` routing to 3 distinct ClosestHit hit groups (plus an `AnyHit` shader setting bit `0x0080_0000`), `FORCE_NON_OPAQUE` vs `FORCE_OPAQUE`, `TRIANGLE_CULL_DISABLE`, and `FRONT_COUNTERCLOCKWISE`. Confirmed identical bit-for-bit ray results `[11000001, dead0000, dead0000, 22000002, dead0000, dead0000, 33800003, 33000004, 11000005, 11000005, 22000006, dead0000, dead0000, 22000007]` on both adapters.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu cargo (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `fbColorSamples=0xf`, `fbDepthSamples=0xf`, `sampleRate=true`, `rt=true`):
  - `entry472_`: **4 passed, 0 failed, 0 ignored** (`0.93s`)
  - `entry469_`: **4 passed, 0 failed, 0 ignored** (`0.98s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `fbColorSamples=0xd`, `fbDepthSamples=0xd`, `sampleRate=true`, `rt=true`):
  - `entry472_`: **4 passed, 0 failed, 0 ignored** (`1.44s`)
  - `entry469_`: **4 passed, 0 failed, 0 ignored** (`0.58s`)
- Policy token and em/en dash scan across all touched files: 0 hits.
