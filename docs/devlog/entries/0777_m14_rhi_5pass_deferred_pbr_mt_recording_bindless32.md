# Entry #777: M14 `al-rhi` Dual-Adapter 5-Pass Deferred PBR, 32-Texture Bindless Indirect, and 4-Thread Command-List Recording

**Date:** 2026-12-24
**Branch:** `entry777-m14-rhi-5pass-deferred-pbr-mt-recording-bindless32`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry777_deferred_pbr_bindless32_and_mt_recording.rs` to validate three AAA engine-scale D3D12-on-Vulkan workloads end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **5-Pass Deferred PBR + Compute Tile Light-Culling + HDR Bloom + ACES Tone-Map Frame Graph:**
   - **Pass 1 (Geometry -> 3 MRT G-Buffer + Depth):** Draws three 3D-style scene quads (a bright warm hero quad at `z=0.25`, a tilted metallic blue-teal quad at `z=0.50`, and a matte green quad at `z=0.75`) into three simultaneous render targets (`R8G8B8A8_UNORM` albedo, `R16G16B16A16_FLOAT` normal, `R8G8B8A8_UNORM` roughness/metallic) plus a `D32_FLOAT` depth buffer (`64x64`).
   - **Pass 2 (Compute Tile Light-Culling):** Splits the screen into `8x8` tiles (`64` tiles total), reads the depth buffer as an `R32_FLOAT` SRV, computes per-tile `[minZ, maxZ]` depth bounds in groupshared memory via `InterlockedMin`/`InterlockedMax`, and culls 32 dynamic point lights against each tile's screen-space AABB and depth range into `RWStructuredBuffer<uint>`.
   - **Pass 3 (Compute Deferred PBR Lighting):** Reads all 3 G-Buffer SRVs, depth SRV, light array, and per-tile culled light lists, evaluating Cook-Torrance GGX PBR lighting into a `64x64` `R16G16B16A16_FLOAT` HDR UAV texture.
   - **Pass 4 (Compute HDR Bright-Pass + Separable Bloom):** Runs a half-resolution (`32x32`) bright-pass filter (`> 1.0`) combined with a 5-tap horizontal Gaussian blur (`BLOOM_A`) followed by a 5-tap vertical Gaussian blur (`BLOOM_B`).
   - **Pass 5 (Graphics ACES Tone-Map + Bloom Composite):** Composites the full-res HDR scene with the linearly upsampled half-res bloom buffer, applies the Narkowicz ACES filmic curve, and outputs to an `R8G8B8A8_UNORM_SRGB` target.
   - Verifies exact tile light-culling counts (`hero=2, metal=1, matte=1, sky=0` out of 32 lights), exact matching hero (`[255, 255, 255, 255]`), bloom halo (`[177, 149, 75, 255]` in unlit sky next to the hero quad), metallic (`[120, 214, 225, 255]`), matte (`[170, 230, 186, 255]`), and dark void (`[0, 0, 0, 255]`) pixels across both adapters.
2. **32-Texture Bindless Material Array + Single `ExecuteIndirect` 32-Draw Scene:**
   - Uploads 32 distinct `2x2` `R8G8B8A8_UNORM` checkerboard textures into a bindless `Texture2D<float4> gMaterials[32]` descriptor array.
   - Populates 32 multi-argument indirect draw records (`stride=64`, VS tile transform root constants + PS permuted `material_id` root constants + `DrawIndexedInstanced`) and executes all 32 draws in a single `ExecuteIndirect` call using `NonUniformResourceIndex` sampling across an `8x4` tile grid (`128x64`).
   - Verifies all `8192/8192` pixels bit-exact on both adapters.
3. **4-Thread Concurrent Command-List Recording + Deterministic Batched `ExecuteCommandLists`:**
   - Spawns 4 OS threads synchronized at a `Barrier(4)` that concurrently record 4 independent quadrant command lists (4 `16x16` sub-tile draws per quadrant, 16 draws total, zero shared mutable state).
   - Joins all 4 threads and submits the clear, 4 quadrant command lists, and readback in a single batched `execute_command_lists` call, verifying all `4096/4096` pixels bit-exact and zero leaked slabs, tracked bytes, or pending destructions on teardown.

No extra `al-rhi` source changes were required: 3-MRT + `D32_FLOAT` G-Buffer rendering, depth-as-`R32_FLOAT` compute SRV reads, groupshared tile light-culling, multi-pass compute UAV/SRV transitions, `R8G8B8A8_UNORM_SRGB` hardware encoding, 32-entry bindless `NonUniformResourceIndex` arrays with multi-arg `ExecuteIndirect`, and concurrent 4-thread command-list recording all passed cleanly on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry777_deferred_pbr_bindless32_and_mt_recording.rs`
- `docs/devlog/entries/0777_m14_rhi_5pass_deferred_pbr_mt_recording_bindless32.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry777_5pass_deferred_pbr_tile_cull_bloom_aces_dual_adapter` | PASS (`tiles=(2,1,1,0) hero=[255,255,255,255] halo=[177,149,75,255] metal=[120,214,225,255] matte=[170,230,186,255] dark=[0,0,0,255] halo_px=393 dark_px=2727`) | PASS (`tiles=(2,1,1,0) hero=[255,255,255,255] halo=[177,149,75,255] metal=[120,214,225,255] matte=[170,230,186,255] dark=[0,0,0,255] halo_px=388 dark_px=2732`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry777_bindless32_materials_and_execute_indirect_32draws_dual_adapter` | PASS (`8192/8192` bit-exact pixels across 32 bindless textures & 32 indirect draws) | PASS (`8192/8192` bit-exact pixels across 32 bindless textures & 32 indirect draws) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry777_mt_4thread_command_list_recording_and_batched_exec_dual_adapter` | PASS (`4096/4096` bit-exact pixels across 4 concurrent OS threads, 16 draws in 1 batch) | PASS (`4096/4096` bit-exact pixels across 4 concurrent OS threads, 16 draws in 1 batch) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry777_deferred_pbr_bindless32_and_mt_recording -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry777_deferred_pbr_bindless32_and_mt_recording -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.33s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-777`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-777`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry777_deferred_pbr_bindless32_and_mt_recording -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry777_deferred_pbr_bindless32_and_mt_recording -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.72s`).
