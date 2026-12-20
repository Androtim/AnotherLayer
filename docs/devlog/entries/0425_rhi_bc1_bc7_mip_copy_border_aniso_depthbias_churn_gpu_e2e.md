# Entry #425: Live GPU E2E for BC1-BC7 Full Mip Chains, Sampler Edge Cases, Depth Bias, Multi-Viewport/Scissor, and 128-Cycle Resource Churn

- Date: 2026-12-20
- Branch: `entry425-rhi-bc1-bc7-mip-copy-border-aniso-depthbias-churn-gpu-e2e` (base `b2e07d4`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0425_rhi_bc1_bc7_mip_copy_border_aniso_depthbias_churn_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Audited `crates/al-rhi/src/d3d12_vk_exec` across block-compressed texture transfers and views (`ffi.rs`, `memory.rs`, `submit.rs`), sampler creation and LOD/border/anisotropy/address-mode translation (`descriptors.rs`, `ffi.rs`), rasterizer depth bias and multi-viewport/multi-scissor state (`pipelines.rs`, `submit.rs`), and resource retirement (`memory.rs`), and added a 4-test live GPU E2E suite in [entry425_bc1_bc7_mip_copy_border_aniso_depthbias_churn_gpu_e2e.rs](../../../crates/al-rhi/tests/entry425_bc1_bc7_mip_copy_border_aniso_depthbias_churn_gpu_e2e.rs). No `crates/al-rhi` execution bugs were uncovered.

## Audit Findings

- **BC1-BC7 transfers and views:** `bc_block_bytes` maps 8-byte blocks (`BC1`, `BC4`) and 16-byte blocks (`BC2`, `BC3`, `BC5`, `BC6H`, `BC7`), `dxgi_to_vk_image_format` maps all 8 tested formats to their exact Vulkan block formats (`133`, `134`, `137`, `139`, `141`, `143`, `145`, `146`), and `CopyBufferToTexture` / `CopyTextureToBuffer` compute `buffer_row_length = row_blocks * 4` and `buffer_image_height = blocks_y * 4`, cleanly handling 2x2 and 1x1 mip tails under both 256-byte aligned and tightly packed row pitches.
- **Sampler state:** `sanitize_sampler_lod_and_aniso`, `resolve_sampler_border`, and `d3d12_address_to_vk` clamp bias/anisotropy/LOD against live physical device limits and preserve static border colors, `anisotropyEnable`, and `MIRROR_CLAMP_TO_EDGE` (enabled via Vulkan 1.2 features in `vulkan.rs`).
- **Depth bias and multi-viewport/scissor:** Graphics pipelines keep `depth_bias_enable = 1` with `VK_DYNAMIC_STATE_DEPTH_BIAS` active so both dynamic `SetDepthBias` (including `depthBiasClamp` and slope-scaled bias) and PSO-baked bias apply consistently; `fill_multi_viewports_and_scissors` pairs viewport and scissor arrays for `vkCmdSetViewportWithCount` / `vkCmdSetScissorWithCount`.
- **Resource retirement:** `destroy_resource` releases buffers, images, views, and slab allocations immediately when idle or behind timeline fences when work is in flight, returning `tracked_allocated_bytes` and slab residency back to baseline.

## Test Coverage

1. `entry425_bc1_bc7_full_mip_chain_copy_sample_live_gpu_e2e`:
   - Uploads hand-encoded 5-mip (`16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1`) textures for `BC1_UNORM`, `BC1_UNORM_SRGB`, `BC3_UNORM`, `BC4_UNORM`, `BC5_UNORM`, `BC6H_UF16` (Mode 11 direct 10-bit endpoints), `BC7_UNORM` (Mode 6, tightly packed row pitch), and `BC7_UNORM_SRGB` (Mode 6).
   - Samples every mip level via `SampleLevel` in `cs_6_5`, checks sRGB linearization (linear alpha preserved), confirms HDR `BC6H_UF16` values `> 1.0`, verifies bit-exact `CopyTextureToBuffer` block round-trips on mip 0 (`16x16`), mip 3 (`2x2`), and mip 4 (`1x1`) for `BC1_UNORM` and `BC7_UNORM`, and verifies BC1 1-bit alpha punch-through (`c0 <= c1`, index 3 -> `(0, 0, 0, 0)`) in a `vs_6_5 -> ps_6_5` draw.
2. `entry425_sampler_border_aniso_lod_address_modes_live_gpu_e2e`:
   - Verifies `TransparentBlack`, `OpaqueBlack`, and `OpaqueWhite` static border colors, exact `MinLOD`/`MaxLOD` clamping (`[2, 2]`, `[1, 3]` sampled at 5.0, `[4, 4]`), `MipLODBias` (`0.0`, `2.0`, `4.0`) in uniform control flow, `Anisotropic 16x` vs isotropic trilinear under 16:1 UV stretch (`aniso=[1.0, 0.0, 0.0, 1.0]` mip 0 red vs `iso=[0.0, 0.0, 1.0, 1.0]` higher mip blue on both adapters), and `Wrap`, `Mirror`, `Clamp`, and `MirrorOnce` address modes.
3. `entry425_depth_bias_clamp_slope_and_multi_viewport_scissor_live_gpu_e2e`:
   - Verifies positive/negative constant `DepthBias`, `DepthBiasClamp` preventing an extreme negative bias from beating closer geometry, positive/negative `SlopeScaledDepthBias` on sloped triangles, and PSO-baked negative depth bias without dynamic `SetDepthBias`.
   - Renders 4 viewports with independent asymmetric scissor rectangles via `vs_6_5 -> gs_6_5 -> ps_6_5` (`SV_ViewportArrayIndex`) and verifies all 4,096 pixels of the `64x64` target.
4. `entry425_resource_churn_zero_leak_128_cycles_live_gpu_e2e`:
   - Runs 128 iterations creating, uploading (`RGBA8` + `BC7`), rendering, reading back bit-exact pixels, and destroying all transient textures and buffers.
   - Verifies zero leak and zero queue residue on both adapters: `tracked=0 (baseline=0)`, `slabs=0 (warmup=0)`, `slab_bytes=0 (warmup=0)`, `pending_destroys=0`, `pending_slab_retires=0`.

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Lavapipe (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `aniso=true(16.0)`, `db_clamp=true`, `multi_vp=true`, `gs=true`):
  - `entry425_`: **4 passed, 0 failed, 0 ignored** (0.75s)
  - `entry422_`: **4 passed, 0 failed, 0 ignored** (0.86s)
  - `entry421_`: **4 passed, 0 failed, 0 ignored** (0.90s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `aniso=true(16.0)`, `db_clamp=true`, `multi_vp=true`, `gs=true`):
  - `entry425_`: **4 passed, 0 failed, 0 ignored** (0.33s)
  - `entry422_`: **4 passed, 0 failed, 0 ignored** (0.63s)
  - `entry421_`: **4 passed, 0 failed, 0 ignored** (0.41s)
