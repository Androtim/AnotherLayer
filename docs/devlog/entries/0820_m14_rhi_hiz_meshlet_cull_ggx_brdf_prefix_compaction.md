# Entry #820: M14 `al-rhi` Dual-Adapter Hi-Z Depth Pyramid + Meshlet Occlusion Cull, GGX Split-Sum BRDF LUT + Prefiltered Roughness Mips + PBR Floor, and `groupshared` Prefix-Sum Stream Compaction + Indirect Soft Particles

**Date:** 2026-12-24
**Branch:** `entry820-m14-rhi-hiz-meshlet-cull-ggx-brdf-prefix-compaction`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry820_hiz_meshlet_cull_ggx_brdf_prefix_compaction.rs` to verify three real-time AAA D3D12-on-Vulkan compute-to-graphics pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Hi-Z Depth Pyramid + Meshlet/Cluster Occlusion Culling + Count-Buffered Indirect Draw (`entry820_hiz_depth_pyramid_meshlet_occlusion_cull_and_indirect_draw_dual_adapter`):**
   - Graphics Pass 1 (`vs_5_0` depth-only) renders two solid occluders (a left wall at `z=0.25` and an upper-right pillar at `z=0.35`) into a `64x64` `D32_FLOAT` depth buffer.
   - Compute Pass 2 (`cs_5_0`) copies the `D32_FLOAT` depth buffer into mip 0 of a 7-level `64x64` `R32_FLOAT` Hi-Z pyramid (`64x64` down to `1x1`), and Compute Passes 3..8 build conservative `max` mips 1..6 via `RWTexture2D<float>` with explicit UAV barriers between levels.
   - Compute Pass 9 (`cs_5_0`) tests 32 meshlet clusters (8 out-of-frustum, 10 Hi-Z occluded behind the wall/pillar, 6 in front of occluders, 8 in open unoccluded space) against frustum bounds and the Hi-Z pyramid via `SampleLevel`, compacting surviving `DrawIndexedArguments` and an atomic draw count.
   - Graphics Pass 10 (`vs_5_0` + `ps_5_0`) renders surviving clusters via count-buffered `DrawIndexedIndirect` (`count_buf_id`) against the pre-filled depth buffer.
   - Verifies exact Hi-Z pyramid values across mips 0, 3, and 6 (`0.000000` max error on both adapters), exact `14/32` survival count and `32/32` per-cluster mask match, `4096/4096` pixels against the CPU reference (`max_lsb_err=1` on both adapters), and zero-leak teardown.

2. **GGX Split-Sum BRDF LUT (`R16G16_FLOAT`) + 4-Level Prefiltered Roughness Mips + PBR Floor (`entry820_ggx_brdf_lut_prefiltered_roughness_mips_and_pbr_floor_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) integrates a `64x64` 2D GGX split-sum BRDF LUT (`R16G16_FLOAT`) using 32-sample Hammersley quasi-Monte Carlo importance sampling and Smith-GGX geometry.
   - Compute Passes 2..5 (`cs_5_0`) generate a 4-level prefiltered specular radiance mip chain (`64x64`, `32x32`, `16x16`, `8x8` `R16G16B16A16_FLOAT`) with weighted roughness downsampling across mip levels.
   - Graphics Pass 6 (`vs_5_0` + `ps_5_0`) renders a `64x64` roughness/metallic gradient PBR floor sampling the BRDF LUT and `SampleLevel` roughness mip chain with Schlick Fresnel and ACES tonemapping into `R8G8B8A8_UNORM`.
   - Verifies BRDF LUT accuracy (`max_brdf_err=0.00146` on RTX 4060 Ti, `0.00195` on Lavapipe; `max_energy=1.000`), strong specular mip peak energy falloff (`8.898` at mip 0 down to `4.750` at mip 3), metallic gold vs dielectric blue material response, `4096/4096` pixels against the CPU oracle (`max_lsb_err=1` on both adapters), and zero-leak teardown.

3. **GPU `groupshared` Parallel Exclusive Prefix Sum Stream Compaction + Indirect Soft Particles (`entry820_gpu_prefix_sum_stream_compaction_and_indirect_particles_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`, `[numthreads(256, 1, 1)]`, 4 workgroups) executes a Blelloch `groupshared` parallel exclusive prefix sum over 1,024 mixed alive/dead particles, outputting local offsets and per-block totals.
   - Compute Pass 2 (`cs_5_0`, `[numthreads(4, 1, 1)]`) scans the 4 block totals in `groupshared` memory and writes the `DrawInstanced` indirect argument buffer `(vertexCount=6, instanceCount=498, startVertex=0, startInstance=0)`.
   - Compute Pass 3 (`cs_5_0`) scatters surviving particles in strict original order into a dense instance buffer.
   - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) rasterizes additive alpha-blended (`SRC_ALPHA + ONE`) radial soft particle quads via `DrawIndirect` into `64x64` `R8G8B8A8_UNORM`.
   - Verifies exact compacted live count (`498/1024`), strict order preservation (`498/498` monotonically increasing source indices and payloads), `4096/4096` blended pixels against the CPU oracle (`max_lsb_err=5` on both adapters), and zero-leak teardown.

No `al-rhi` runtime source changes were needed: multi-mip `RWTexture2D` compute pyramid construction + `SampleLevel` mip sampling, `R16G16_FLOAT` storage image + SRV sampling, `groupshared` Blelloch prefix-sum compaction, count-buffered `DrawIndexedIndirect`, and additive-blended `DrawIndirect` all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry820_hiz_meshlet_cull_ggx_brdf_prefix_compaction.rs`
- `docs/devlog/entries/0820_m14_rhi_hiz_meshlet_cull_ggx_brdf_prefix_compaction.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry820_hiz_depth_pyramid_meshlet_occlusion_cull_and_indirect_draw_dual_adapter` | PASS (`draw_count=14/32, mask=32/32, hiz_err=0.000000, lit_px=668, pixels=4096/4096, exact=3888, max_lsb_err=1`) | PASS (`draw_count=14/32, mask=32/32, hiz_err=0.000000, lit_px=668, pixels=4096/4096, exact=3972, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry820_ggx_brdf_lut_prefiltered_roughness_mips_and_pbr_floor_dual_adapter` | PASS (`max_brdf_err=0.00146, max_energy=1.000, env_peak=8.898->4.750, pixels=4096/4096, exact=3447, max_lsb_err=1`) | PASS (`max_brdf_err=0.00195, max_energy=1.000, env_peak=8.898->4.750, pixels=4096/4096, exact=3713, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry820_gpu_prefix_sum_stream_compaction_and_indirect_particles_dual_adapter` | PASS (`live=498/1024, order_exact=498/498, lit_px=1248, bright_px=33, pixels=4096/4096, exact=2716, max_lsb_err=5`) | PASS (`live=498/1024, order_exact=498/498, lit_px=1250, bright_px=35, pixels=4096/4096, exact=2715, max_lsb_err=5`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --test entry820_hiz_meshlet_cull_ggx_brdf_prefix_compaction --lib -j 4 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry820_hiz_meshlet_cull_ggx_brdf_prefix_compaction -j 4 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`2.08s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry820_hiz_meshlet_cull_ggx_brdf_prefix_compaction --lib -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry820_hiz_meshlet_cull_ggx_brdf_prefix_compaction -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.97s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-820`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-820`: passed.
