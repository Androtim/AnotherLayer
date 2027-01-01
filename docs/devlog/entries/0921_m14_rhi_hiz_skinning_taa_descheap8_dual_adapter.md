# Entry #921: M14 `al-rhi` Dual-Adapter Compute Hi-Z Depth Pyramid + Occlusion Test, Compute GPU Skinning -> `VERTEX_AND_CONSTANT_BUFFER` Barrier -> 3D Draw, 4-Frame Subpixel-Jittered TAA Ping-Pong Accumulation, and Single-Heap 8-Material `SetGraphicsRootDescriptorTable` Offset Mosaic E2E

**Date:** 2027-01-01
**Branch:** `feat/entry921-m14-gpu-hiz-skinning-taa-descheap8`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry921_hiz_skinning_taa_descheap8_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Hi-Z Depth Pyramid -> Occlusion Test (`entry921_compute_hiz_depth_pyramid_occlusion_dual_adapter`):**
   - Pass 1 renders a two-tier occluder wall (left half at `z = 0.25`, upper-middle shelf at `z = 0.50`, open space at clear depth `1.0`) into a `64x64` `D32_FLOAT` depth buffer.
   - Compute Passes 2..5 run 4 conservative MAX depth downsample passes building a 4-level `R32_FLOAT` Hi-Z pyramid (`32x32 -> 16x16 -> 8x8 -> 4x4`) with explicit UAV barriers between mip levels.
   - Compute Pass 6 runs a Hi-Z occlusion query over 8 screen-space AABBs spanning all 4 mip levels (4 occluded behind the wall/shelf, 4 visible in front of the wall or in open space), writing per-AABB flags and atomically assembling the 8-bit visibility mask via `InterlockedOr`.
   - Readback verifies the exact `4x4` coarse Hi-Z mip against the CPU reference and the exact interleaved 8-bit visibility mask (`0xa5`, `per_aabb=[1, 0, 1, 0, 0, 1, 0, 1]`) on both adapters, plus strict zero-leak teardown.

2. **Compute GPU Skinning -> `VERTEX_AND_CONSTANT_BUFFER` Barrier -> 3D Draw (`entry921_compute_gpu_skinning_vb_barrier_draw_dual_adapter`):**
   - Compute Pass 1 transforms 18 rest-pose vertices across 3 quads (100% Bone 0, 50/50 Bone 0 + Bone 1 weighted blend, and 100% Bone 1) using 2-bone affine joint matrices and writes deformed `(float4 pos, float4 color)` vertices into an `RWByteAddressBuffer`.
   - Issues an explicit `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER` barrier on the skinned buffer and binds it directly as a vertex buffer in Graphics Pass 2 (`SetVertexBuffers`).
   - Readback verifies all 18 skinned vertices (`max_pos_err=0.000000`) and all `4096/4096` rendered pixels (`max_diff=0` on both adapters) landing at exact deformed screen positions, plus strict zero-leak teardown.

3. **4-Frame Subpixel-Jittered TAA Ping-Pong Accumulation + Neighborhood Clamp (`entry921_taa_4frame_jitter_pingpong_clamp_dual_adapter`):**
   - Runs 4 subpixel-jittered frames using centered Halton(2, 3) offsets, rendering an angled high-contrast triangle into `CurrentRTV` and resolving `HistoryA <-> HistoryB` ping-pong in compute with a 3x3 neighborhood min/max AABB clamp.
   - Readback confirms single-frame `CurrentRTV` is strictly binary while 4-frame resolved `HistoryB` produces `100` smooth antialiased intermediate edge pixels strictly along the 3x3 edge neighborhood, crisp interior stability (`taa_fg=843`), crisp exterior stability (`taa_bg=3153`), and zero overshoot on both adapters, plus strict zero-leak teardown.

4. **Single-Heap 8-Material `SetGraphicsRootDescriptorTable` Offset Mosaic (`entry921_single_heap_8material_desc_table_mosaic_dual_adapter`):**
   - Allocates ONE shader-visible `CBV_SRV_UAV` descriptor heap holding 16 contiguous slots (8 distinct `16x16` `R8G8B8A8_UNORM` textures + 8 distinct 256-byte-aligned CBVs).
   - Issues 8 draws in one render pass, switching descriptor-table GPU handle offsets per draw (`gpu_base + mat_idx * 2 * increment`) into a `64x64` 4x2 tile mosaic RTV.
   - Readback verifies all `4096/4096` pixels across all 8 mutually distinct tiles match exact expected colors (`max_diff=1` on RTX 4060 Ti, `max_diff=0` on Lavapipe) with zero cross-tile bleed across every vertical and horizontal seam, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry921_hiz_skinning_taa_descheap8_dual_adapter.rs`
- `docs/devlog/entries/0921_m14_rhi_hiz_skinning_taa_descheap8_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry921_compute_hiz_depth_pyramid_occlusion_dual_adapter` | PASS (`vis_mask=0xa5 (4 visible / 4 occluded), per_aabb=[1,0,1,0,0,1,0,1], mip3=4x4 exact`) | PASS (`vis_mask=0xa5 (4 visible / 4 occluded), per_aabb=[1,0,1,0,0,1,0,1], mip3=4x4 exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry921_compute_gpu_skinning_vb_barrier_draw_dual_adapter` | PASS (`verts=18/18, max_pos_err=0.000000, pixels=4096/4096, max_diff=0`) | PASS (`verts=18/18, max_pos_err=0.000000, pixels=4096/4096, max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry921_taa_4frame_jitter_pingpong_clamp_dual_adapter` | PASS (`taa_fg=843, taa_bg=3153, aa_edge_px=100, interior=[235,204,61,255], exterior=[25,36,61,255]`) | PASS (`taa_fg=843, taa_bg=3153, aa_edge_px=100, interior=[235,204,61,255], exterior=[26,36,61,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry921_single_heap_8material_desc_table_mosaic_dual_adapter` | PASS (`8/8 distinct tiles, pixels=4096/4096, max_diff=1, zero cross-tile bleed`) | PASS (`8/8 distinct tiles, pixels=4096/4096, max_diff=0, zero cross-tile bleed`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry921_hiz_skinning_taa_descheap8_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.87s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry921_hiz_skinning_taa_descheap8_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.54s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
