# Entry #831: M14 `al-rhi` Dual-Adapter 4x MSAA + Alpha-to-Coverage Resolve, Multi-Queue Compute Wave Sim + Timeline Sync Water Shading, and Bindless 64-Texture 8x8 Material Grid

**Date:** 2026-12-24
**Branch:** `entry831-m14-rhi-msaa4-a2c-multiqueue-wave-bindless64`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry831_msaa4_a2c_multiqueue_wave_bindless64.rs` to verify three real-time AAA D3D12-on-Vulkan rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **4x MSAA + Alpha-to-Coverage Gradient Grate + Hardware `ResolveSubresource` + Composite (`entry831_msaa4_alpha_to_coverage_and_resolve_subresource_dual_adapter`):**
   - Graphics Pass 1a (`vs_5_0` + `ps_5_0`, `sample_count = 4`, depth test/write enabled) renders two overlapping angled triangles at distinct depths (`z = 0.3` front cyan, `z = 0.6` back orange) into a `64x64` 4x MSAA `R8G8B8A8_UNORM` target + 4x MSAA `D32_FLOAT` depth buffer.
   - Graphics Pass 1b (`sample_count = 4`, `alpha_to_coverage_enable = true`) renders a 5-band alpha-to-coverage gradient grate (`alpha = 0.00, 0.25, 0.50, 0.75, 1.00`) with vertical transparent bar gaps into the right half of the MSAA target.
   - Executes hardware `ResolveSubresource` (`4x -> 1x`) and Graphics Pass 2 (`sample_count = 1`) compositing the resolved image with color grading and a 2-pixel cyan border frame.
   - Verifies `1528/1528` interior pixels (`232` depth-occluded overlap pixels), `136` smooth intermediate MSAA edge pixels, 5 monotonically increasing quantized alpha-to-coverage bands (`[0.122, 0.314, 0.510, 0.702, 0.898]` on RTX 4060 Ti; `[0.122, 0.318, 0.514, 0.706, 0.902]` on Lavapipe), `266/266` clean grate gaps, `4096/4096` composited pixels (`max_lsb <= 1`), and strict zero-leak teardown.

2. **Multi-Queue Compute Wave Equation Simulation + Timeline Fence Sync + Water Shading (`entry831_multiqueue_compute_wave_sim_timeline_sync_and_water_shade_dual_adapter`):**
   - Uploads a Gaussian droplet impulse into `64x64` `R32_FLOAT` ping-pong heightfield textures on the Direct queue and signals a Vulkan timeline fence (`value = 1`).
   - Runs an 8-step damped 2D shallow-water wave equation (`c2 = 0.22`, `damping = 0.985`) across two Compute queue batches (`D3d12ExecQueueKind::Compute`, 4 steps each) chained via timeline fence waits and signals (`1 -> 2 -> 3`).
   - Direct/Graphics queue waits on timeline fence value `3`, transitions the final heightfield to SRV, and renders normal-mapped Schlick Fresnel + Blinn-Phong specular water shading into `64x64` `R8G8B8A8_UNORM` (`3 -> 4`).
   - Verifies timeline fence completion (`4`), outward wave ring propagation (`center = -0.1367`, `ring_peak = 0.1575` vs CPU `0.1575`), `4096/4096` heightfield texels (`max_h_err = 1.49e-8` on RTX 4060 Ti, `0.00e0` on Lavapipe), `4096/4096` water-shaded pixels (`max_lsb <= 1`), and strict zero-leak teardown.

3. **Bindless 64-Texture Descriptor Table + Single-Pass 8x8 Material Grid (`entry831_bindless_64_texture_table_and_8x8_material_grid_dual_adapter`):**
   - Creates 64 distinct procedural `8x8` `R8G8B8A8_UNORM` `Texture2D` SRVs bound in a single 64-entry `DescriptorArray` (`Texture2D<float4> g_materials[64] : register(t0)`).
   - Renders an `8x8` grid (`64` instances in `1` draw call) dynamically indexing `g_materials[NonUniformResourceIndex(mat_id)]` through a permuted per-tile material ID table (`(tile * 17 + 5) % 64`).
   - Verifies all `64/64` tiles, `64` unique tile signatures, `4096/4096` exact pixels (`max_lsb = 0` on both adapters), and strict zero-leak teardown.

No `al-rhi` runtime source changes were needed: 4x MSAA color/depth + alpha-to-coverage + hardware `ResolveSubresource`, multi-queue Compute/Direct timeline fence synchronization with `R32_FLOAT` ping-pong textures, and 64-entry bindless `Texture2D` descriptor array indexing all passed with zero leaks on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry831_msaa4_a2c_multiqueue_wave_bindless64.rs`
- `docs/devlog/entries/0831_m14_rhi_msaa4_a2c_multiqueue_wave_bindless64.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry831_msaa4_alpha_to_coverage_and_resolve_subresource_dual_adapter` | PASS (`interior=1528/1528, overlap=232, smooth_edges=136, a2c=[0.122,0.314,0.510,0.702,0.898], gaps=266/266, composite=4096/4096 max_lsb=1`) | PASS (`interior=1528/1528, overlap=232, smooth_edges=136, a2c=[0.122,0.318,0.514,0.706,0.902], gaps=266/266, composite=4096/4096 max_lsb=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry831_multiqueue_compute_wave_sim_timeline_sync_and_water_shade_dual_adapter` | PASS (`queues=(1,0), fence=4, center=-0.1367, ring_peak=0.1575, max_h_err=1.49e-8, height=4096/4096, water=4096/4096 max_lsb=1`) | PASS (`queues=(1,0), fence=4, center=-0.1367, ring_peak=0.1575, max_h_err=0.00e0, height=4096/4096, water=4096/4096 max_lsb=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry831_bindless_64_texture_table_and_8x8_material_grid_dual_adapter` | PASS (`draw_calls=1, tiles=64/64, unique_tiles=64, pixels=4096/4096, max_lsb=0`) | PASS (`draw_calls=1, tiles=64/64, unique_tiles=64, pixels=4096/4096, max_lsb=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --test entry831_msaa4_a2c_multiqueue_wave_bindless64 --lib -j 4 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry831_msaa4_a2c_multiqueue_wave_bindless64 -j 4 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`12.20s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry831_msaa4_a2c_multiqueue_wave_bindless64 --lib -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry831_msaa4_a2c_multiqueue_wave_bindless64 -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.63s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-831`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-831`: passed.
