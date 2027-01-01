# Entry #885: M14 `al-rhi` Dual-Adapter 4-Slice Cascaded Shadow Map `Texture2DArray` Depth + PCF, Compute `AppendStructuredBuffer` UAV Counter Compaction -> Indirect Draw, `R8G8B8A8_UNORM_SRGB` Hardware Linear-Space Blending Parity, and Persistent `VkPipelineCache` Cold-Save / Warm-Reload Parity E2E

**Date:** 2027-01-01
**Branch:** `entry885-m14-rhi-csm-uavcounter-srgb-psocache-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry885_csm_uavcounter_srgb_psocache_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **4-Cascade Shadow Map (`Texture2DArray` 4-Slice `R32_TYPELESS` / `D32_FLOAT` / `R32_FLOAT`), Per-Slice Depth Rendering, and Cascade-Selected PCF Sampling (`entry885_csm_4slice_texture2darray_depth_pcf_dual_adapter`):**
   - Creates a 4-slice `32x32` `Texture2DArray` depth resource (`DXGI_FORMAT_R32_TYPELESS`, `is_depth: true`), clears each slice independently to `1.0`, and renders a distinct `12x12` occluder quad at depth `0.25` into each of slices `0..4`.
   - Transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE`, binds the 4-slice array as `Texture2DArray<float>` (`DXGI_FORMAT_R32_FLOAT`, `D3D12_SRV_DIMENSION_TEXTURE2DARRAY`) paired with a `SamplerComparisonState` (`COMPARISON_MIN_MAG_MIP_LINEAR`, `LESS`), and executes a `64x64` 2x2 quadrant receiver pass calling `SampleCmpLevelZero`.
   - Verifies exact `4096/4096` lit vs shadowed pixel parity across all 4 cascades (`lit=3520`, `shadowed_per_cascade=[144, 144, 144, 144]`, `max_diff=1 LSB`) + zero-leak teardown.

2. **Compute `AppendStructuredBuffer` Counter UAV Particle Compaction -> `CopyBufferRegion` into Indirect Draw Arg -> Graphics Render (`entry885_uav_counter_particle_compaction_indirect_draw_dual_adapter`):**
   - Uploads 32 deterministic particles on an `8x4` grid where exactly 18 survive (`((i * 7 + 3) % 32) < 18`).
   - Dispatches a `cs_6_0` compute shader using `AppendStructuredBuffer<Particle>` (backed by a device-local `UavCounter` SSBO with atomic increment) to compact the 18 survivors into a tight buffer.
   - Uses GPU `CopyBufferRegion` to patch the live atomic counter directly into `D3D12_DRAW_ARGUMENTS::InstanceCount` (byte offset `4`) and executes `DrawIndirect` to render one `4x4` colored quad per surviving particle.
   - Verifies exact GPU readback surviving count (`18/32`) and `4096/4096` pixel parity (`288` particle pixels + `3808` background pixels, `max_diff=1 LSB`) + zero-leak teardown.

3. **`R8G8B8A8_UNORM_SRGB` Hardware sRGB-to-Linear Read + Linear-Space Alpha Blending + Linear-to-sRGB Write (`entry885_srgb_hw_linear_blend_parity_dual_adapter`):**
   - Uploads two `64x64` `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` textures (opaque base + semi-transparent overlay with contrasting quadrants) and renders both into a `64x64` `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` RTV (`SRC_ALPHA / INV_SRC_ALPHA`).
   - Verifies `4096/4096` pixels match the exact IEC 61966-2-1 linear-space blend reference (`max_srgb_diff=0 LSB` on RTX 4060 Ti, `1 LSB` on Lavapipe) while diverging by `60 LSB` from naive non-sRGB UNORM blending + zero-leak teardown.

4. **Persistent `D3d12VkExecutor` Pipeline Cache Cold-Save -> Warm-Reload Bit-Exact Parity (`entry885_pipeline_cache_cold_save_warm_reload_parity_dual_adapter`):**
   - Runs a multi-PSO compute + graphics frame (`RWTexture2D<float4>` procedural pattern -> `Texture2D<float4>` vignette post-process) into a fresh temporary cache directory, confirms cold cache miss and `pipelines_compiled >= 2`, tears down resources, and drops the executor cleanly so `Drop` flushes the `.alpc` `VkPipelineCache` blob to disk.
   - Confirms the persisted `.alpc` file exists on disk, constructs a second `D3d12VkExecutor` on the same cache directory, verifies `pipeline_cache_loaded_from_disk == true` with non-zero loaded bytes, re-executes the exact frame, and verifies `4096/4096` bit-exact (`0 LSB`) cold vs warm pixel parity + analytical reference parity + zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry885_csm_uavcounter_srgb_psocache_dual_adapter.rs`
- `docs/devlog/entries/0885_m14_rhi_csm_uavcounter_srgb_psocache_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry885_csm_4slice_texture2darray_depth_pcf_dual_adapter` | PASS (`4096/4096, max_diff=1 LSB, lit=3520, shadowed=[144, 144, 144, 144]`) | PASS (`4096/4096, max_diff=1 LSB, lit=3520, shadowed=[144, 144, 144, 144]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry885_uav_counter_particle_compaction_indirect_draw_dual_adapter` | PASS (`surviving=18/32, pixels=4096/4096, particle_px=288, max_diff=1 LSB`) | PASS (`surviving=18/32, pixels=4096/4096, particle_px=288, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry885_srgb_hw_linear_blend_parity_dual_adapter` | PASS (`4096/4096, max_srgb_diff=0 LSB, max_naive_unorm_gap=60 LSB`) | PASS (`4096/4096, max_srgb_diff=1 LSB, max_naive_unorm_gap=60 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry885_pipeline_cache_cold_save_warm_reload_parity_dual_adapter` | PASS (`alpc=22673 B, loaded=22597 B, cold_vs_warm=4096/4096 bit-exact 0 LSB, ref_max_diff=2 LSB`) | PASS (`alpc=108 B, loaded=32 B, cold_vs_warm=4096/4096 bit-exact 0 LSB, ref_max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry885_csm_uavcounter_srgb_psocache_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`1.64s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry885_csm_uavcounter_srgb_psocache_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.78s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-885`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-885`: passed.
