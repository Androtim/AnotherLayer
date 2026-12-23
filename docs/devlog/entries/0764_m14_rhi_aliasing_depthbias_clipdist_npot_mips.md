# Entry #764: M14 `al-rhi` Dual-Adapter Memory Aliasing, Depth Bias / Clip / Cull Distances, and NPOT Mip Chain

**Date:** 2026-12-23
**Branch:** `entry764-m14-rhi-aliasing-depthbias-clipdist-npot-mips`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry764_aliasing_depthbias_clipdist_and_npot_mips.rs` and wired PSO-level `DepthBiasClamp` support through `D3d12ExecGraphicsPsoExt` into Vulkan pipeline creation and dynamic depth-bias submission. The new suite verifies three major D3D12-on-Vulkan features end-to-end across both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Placed-Resource Memory Aliasing + Compute Reduction + Multi-Format Reuse:** Allocates a single 64 KiB device-local heap (`D3d12ExecHeapSpec`) and places three distinct-format `64x64` render targets at heap offset `0`: `TEX_HDR` (`R16G16B16A16_FLOAT`), `TEX_UINT` (`R32_UINT`), and `TEX_RGBA8` (`R8G8B8A8_UNORM`). Pass 1 renders exact dyadic half-float quadrants into `TEX_HDR`, runs a compute shader reducing all 64 rows into a staging buffer (`64/64` exact row sums), and copies `TEX_HDR` (`4096/4096` exact fp16 pixels). An explicit `AliasingBarrier(TEX_HDR -> TEX_UINT)` transitions the shared backing memory, Pass 2 writes a deterministic per-pixel `u32` hash into `TEX_UINT` (`4096/4096` exact pixels), a second `AliasingBarrier(TEX_UINT -> TEX_RGBA8)` transitions the memory again, and Pass 3 renders an RGBA8 pattern into `TEX_RGBA8` (`4096/4096` exact pixels).
2. **Depth Bias (`DepthBias` + `SlopeScaledDepthBias` + `DepthBiasClamp`), Depth Clip Disable (`DepthClipEnable = false`), and Hardware `SV_ClipDistance[0..2]` + `SV_CullDistance[0]`:**
   - Renders a sloped base plane (`z = 0.2..0.8`) with coplanar sloped decals using negative and positive `DepthBias` + `SlopeScaledDepthBias` + PSO-level `DepthBiasClamp`, proving clean z-fighting resolution (`2048` green left decal pixels, `1536` blue right base pixels) and proving that a huge negative bias (`-500000`, slope `-100.0`) clamped to `-0.002` cannot punch through a `-0.02` white blocker (`512/512` white pixels intact).
   - Renders geometry at `z = -0.5` and `z = +1.5` with `DepthClipEnable = true` (all `4096/4096` fragments clipped) vs `DepthClipEnable = false` (fragments clamped to `0.0` and `1.0` and retained, plus depth-order verification against a `z = 0.5` clear).
   - Renders a fullscreen quad clipped by three hardware `SV_ClipDistance` planes (`1064` interior kept pixels, `2584` clipped exterior pixels) alongside a second fullscreen quad completely culled by `SV_CullDistance0 = -1.0` (`0` leaked pixels).
3. **NPOT Full Mip-Chain (`300x180`, 9 Mip Levels) + `SampleLevel` / `SampleBias` / `minLodClamp` / Odd-Pitch Staging & Cross-Slice `Texture2DArray` Sub-Box Copy:** Uploads all 9 non-power-of-two mip levels (`300x180` down to `1x1`) with 256-byte row-pitch alignment, verifies all 9 mips via compute `SampleLevel`, tests pixel-shader `SampleBias` (`0.0 -> mip 2`, `+2.0 -> mip 4`, `-2.0 -> mip 0`) plus both sampler-level `min_lod = 5.0 -> mip 5` and shader-level `SampleGrad(..., minLodClamp = 3.0) -> mip 3` on a `75x45` target (base LOD `2.0`), copies sub-boxes from mip 0 (`32x32` at `(13, 7)`) and mip 1 (`16x16` at `(5, 3)`) into `Texture2DArray` slices 2 and 3 via `CopyTextureToTextureRegion`, and checks direct odd-pitch readbacks of mip 3 (`37x22`) and mip 8 (`1x1`).

### Plumbing Added in `al-rhi`

- **PSO-level `DepthBiasClamp` (`crates/al-rhi/src/d3d12_vk_exec/types.rs`, `pipelines.rs`, `mod.rs`, `submit.rs`):** Added `depth_bias_clamp: f32` and `with_depth_bias_clamp(...)` to `D3d12ExecGraphicsPsoExt` (preserving `D3d12ExecGraphicsPsoSpec` ABI), hashed it into `gfx_pipeline_prewarm_key`, passed it (sanitized against `supports_depth_bias_clamp()`) to `VkPipelineRasterizationStateCreateInfo::depth_bias_clamp`, and propagated it through `GfxPipelineMeta` into both primary and secondary-bundle dynamic `vkCmdSetDepthBias` calls when no dynamic `SetDepthBias` override is active.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/types.rs`
- `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry764_aliasing_depthbias_clipdist_and_npot_mips.rs`
- `docs/devlog/entries/0764_m14_rhi_aliasing_depthbias_clipdist_npot_mips.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry764_placed_resource_aliasing_hdr_reduce_and_reuse` | PASS (`heap_size=65536`, `hdr=4096/4096`, `reduce=64/64`, `r32_uint=4096/4096`, `rgba8=4096/4096`) | PASS (`heap_size=65536`, `hdr=4096/4096`, `reduce=64/64`, `r32_uint=4096/4096`, `rgba8=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry764_depth_bias_depth_clip_disable_and_clip_cull_distances` | PASS (`bias=(green=2048, white=512, blue=1536)`, `depth_clamp=true`, `cc=(kept=1064, clipped=2584)`) | PASS (`bias=(green=2048, white=512, blue=1536)`, `depth_clamp=true`, `cc=(kept=1064, clipped=2584)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry764_npot_300x180_9mips_lod_bias_and_2darray_subbox` | PASS (`9/9 mips 300x180..1x1`, `SampleBias=(0->m2, +2->m4, -2->m0)`, `sampler_min_lod=5->m5`, `shader_min_lod3=true`, `2darray_slices=(s0=4096, s2=1024+3072, s3=256+3840)`) | PASS (`9/9 mips 300x180..1x1`, `SampleBias=(0->m2, +2->m4, -2->m0)`, `sampler_min_lod=5->m5`, `shader_min_lod3=true`, `2darray_slices=(s0=4096, s2=1024+3072, s3=256+3840)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry764_aliasing_depthbias_clipdist_and_npot_mips -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry764_aliasing_depthbias_clipdist_and_npot_mips -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.09s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-764`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-764`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry764_aliasing_depthbias_clipdist_and_npot_mips -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry764_aliasing_depthbias_clipdist_and_npot_mips -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.85s`).
