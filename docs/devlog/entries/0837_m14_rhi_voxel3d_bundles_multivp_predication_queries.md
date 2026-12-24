# Entry #837: M14 `al-rhi` Dual-Adapter 3D Voxel UAV Raster + Mip-Downsample Raymarch, 4-Viewport Bundle Replay + Root Constants + BaseVertex, and Occlusion Query `SetPredication` + GPU Timestamps

**Date:** 2026-12-24
**Branch:** `entry837-m14-rhi-voxel3d-bundles-multivp-predication-queries`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry837_voxel3d_bundles_multivp_predication_queries.rs` to verify three AAA D3D12-on-Vulkan rendering workflows end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **3D Voxel UAV Rasterization, Compute Mip-Downsample & Soft Voxel AO Raymarch (`entry837_3d_voxel_uav_raster_mip_downsample_and_raymarch_dual_adapter`):**
   - Creates a `32x32x32` 2-mip `R8G8B8A8_UNORM` `Texture3D` volume, clears mip 0 via compute UAV, and rasterizes a `32x32` graphics pass whose pixel shader writes 3D scene primitives (floor slab, red box, green pillar, blue sphere) directly into `RWTexture3D` mip 0.
   - Runs a compute 3D mip-downsample pass (`32^3 -> 16^3`) computing `2x2x2` box-filtered RGBA into mip 1 while accumulating exact mip-0 occupied (`6099`), mip-1 occupied (`805`), and mip-1 fully-occupied (`728`) voxel counts via `InterlockedAdd`.
   - Raymarches the 3D voxel volume in a `64x64` graphics pass using mip-0 hits plus hardware 3D trilinear `SampleLevel(..., 1.0)` on mip 1 for soft voxel ambient occlusion, verifying exact voxel counts, `4096/4096` pixels (`hit_px=2900`, `sky_px=1196`, `max_lsb <= 2` on RTX 4060 Ti and `<= 1` on Lavapipe), and strict zero-leak teardown.

2. **Reusable Bundle Replay Across 4 Viewports/Scissors, Root Constants & Base-Vertex Draws (`entry837_bundle_replay_4_viewports_root_constants_and_base_vertex_dual_adapter`):**
   - Packs 3 distinct indexed meshes into a single shared vertex buffer and 16-bit index buffer with local 0-based indices so non-zero `base_vertex_location` (`0, 4, 8`) and `start_index_location` (`0, 6, 12`) are exercised on every draw.
   - Records a reusable D3D12 Bundle (`ExecuteBundle` / Vulkan secondary command buffer) issuing all 3 indexed draws and replays it 4 times in one frame across 4 inset quadrant viewports/scissors with distinct per-quadrant root constants (`InlineConstants` color tint and NDC scale/flip transform).
   - Verifies `draw_calls == 12`, zero bleed across all `960` margin pixels, 4 mutually distinct quadrants matching the CPU oracle (`4096/4096` pixels, `max_lsb <= 1`), and strict zero-leak teardown.

3. **Occlusion Queries, Hardware `SetPredication` & Monotonic GPU Timestamps (`entry837_occlusion_query_set_predication_and_gpu_timestamps_dual_adapter`):**
   - Renders a depth occluder wall (`z = 0.50`) into a `64x64` color + `D32_FLOAT` target, executes `D3D12_QUERY_TYPE_OCCLUSION` queries on a visible proxy quad (`z = 0.25`) and an occluded proxy quad (`z = 0.75`), and resolves both via `ResolveQueryData` into a device-local predication buffer.
   - Drives hardware `SetPredication` (`EQUAL_ZERO`) directly from those resolved query results so the follow-up green marker executes (`320` pixels) while the follow-up red marker is skipped (`320` pixels remain clear color).
   - Brackets the batch with a `D3D12_QUERY_TYPE_TIMESTAMP` pair confirming monotonic ordering (`t1 >= t0`, `freq = 1000000000 Hz`), verifies exact resolved occlusion sample counts (`256` and `0`), `4096/4096` pixels (`max_lsb <= 1`), and strict zero-leak teardown including `destroy_query_heap`.

No `al-rhi` runtime source changes were needed: pixel-shader `RWTexture3D` UAV writes with 3D compute mip downsampling and trilinear raymarching, 4-viewport reusable secondary command buffer bundles with root constants and base-vertex indexed draws, and occlusion-query-driven hardware `SetPredication` with monotonic GPU timestamps all passed cleanly with zero leaks on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry837_voxel3d_bundles_multivp_predication_queries.rs`
- `docs/devlog/entries/0837_m14_rhi_voxel3d_bundles_multivp_predication_queries.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry837_3d_voxel_uav_raster_mip_downsample_and_raymarch_dual_adapter` | PASS (`mip0_occ=6099, mip1_occ=805, mip1_full=728, hit_px=2900, sky_px=1196, pixels=4096/4096, max_lsb=2`) | PASS (`mip0_occ=6099, mip1_occ=805, mip1_full=728, hit_px=2900, sky_px=1196, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry837_bundle_replay_4_viewports_root_constants_and_base_vertex_dual_adapter` | PASS (`draws=12, margin_px=960, drawn_px=2128, pixels=4096/4096, max_lsb=1`) | PASS (`draws=12, margin_px=960, drawn_px=2128, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry837_occlusion_query_set_predication_and_gpu_timestamps_dual_adapter` | PASS (`conditional_rendering=true, occ_vis=256, occ_hid=0, dt=14848 @ 1GHz, wall_px=1568, vis_marker_px=320, occ_skipped_px=320, pixels=4096/4096, max_lsb=1`) | PASS (`conditional_rendering=true, occ_vis=256, occ_hid=0, dt=20324558 @ 1GHz, wall_px=1568, vis_marker_px=320, occ_skipped_px=320, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --test entry837_voxel3d_bundles_multivp_predication_queries --lib -j 4 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry837_voxel3d_bundles_multivp_predication_queries -j 4 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.90s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry837_voxel3d_bundles_multivp_predication_queries --lib -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry837_voxel3d_bundles_multivp_predication_queries -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.42s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-837`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-837`: passed.
