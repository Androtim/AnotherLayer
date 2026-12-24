# Entry #795: M14 `al-rhi` Dual-Adapter Visibility Buffer + Indirect Shading, HDR Bloom + Luminance Histogram + ACES Tonemap, and Compute Terrain + Multi-Viewport Instanced Draw

**Date:** 2026-12-24
**Branch:** `entry795-m14-rhi-visbuf-hdr-bloom-hist-terrain-quads`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry795_visbuf_hdr_bloom_and_terrain_quads.rs` to verify three modern GPU rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Visibility Buffer + Material Classify + Indirect Compute Shading (`entry795_visbuf_material_classify_and_indirect_shade_dual_adapter`):**
   - Rasterizes 4 overlapping multi-material indexed quads (`R32_UINT` index buffer, `z = 0.80, 0.60, 0.40, 0.20`) plus a 5th deeper draw (`z = 0.90`) rejected by `LESS` depth testing into a `64x64` `R32_UINT` visibility buffer encoding `(material_id << 24) | (draw_id << 16) | prim_id` alongside `D32_FLOAT` depth.
   - Runs a compute classify pass (`cs_5_0`) using `InterlockedAdd` atomic counters to compact every covered pixel into per-material coordinate lists (`RWStructuredBuffer<uint>`), followed by a compact args-build compute pass writing `(ceil(count / 64), 1, 1)` indirect dispatch arguments.
   - Executes per-material indirect compute shading via `ExecuteIndirect` (`D3d12ExecIndirectArg::Dispatch`) reading the compacted lists and visibility buffer SRV to write distinct material responses into `RGBA8_UNORM`.
   - Verifies exact per-material pixel counts (`[492, 800, 940, 620]`, sum `2852/4096` covered pixels), exact indirect dispatch arguments, and all `4096/4096` pixels against the CPU reference (`max_lsb_err = 1`) on both adapters.

2. **HDR Bloom Pyramid + 256-Bin Log-Luminance Histogram + ACES Tonemap (`entry795_hdr_bloom_pyramid_histogram_and_aces_tonemap_dual_adapter`):**
   - Synthesizes a `64x64` `R16G16B16A16_FLOAT` HDR scene (`0.0..8.0` with two bright emissive cores and a dark shadow corner).
   - Computes a 256-bin log-luminance histogram using `groupshared` atomic bins merged via global `InterlockedAdd` into a `RWByteAddressBuffer`, followed by an exposure-adaptation compute pass reducing the weighted histogram into average luminance (`0.3566`) and adapted exposure (`0.7524`).
   - Builds a 5-mip bloom downsample pyramid (`64 -> 32 -> 16 -> 8 -> 4` `RGBA16F` with bright-pass thresholding on mip 0) and a 4-step progressive 3x3 tent-filter upsample additive chain back to `64x64` with explicit UAV barriers per mip, then runs ACES filmic tonemapping and sRGB encoding into `RGBA8_UNORM`.
   - Verifies exact 256-bin histogram counts (`256/256` exact, `sum = 4096`), adapted exposure, strong bloom halo energy around emissive cores (`0.3286` vs `0.0040` in the dark shadow corner), and all `4096/4096` final pixels (`max_lsb_err = 1`) on both adapters.

3. **Compute Terrain/Normal/Splat + Multi-Viewport Dynamic CBV Ring + Instanced Props (`entry795_compute_terrain_splat_and_multi_viewport_instanced_dual_adapter`):**
   - Generates a `64x64` procedural heightmap (`R32_FLOAT`) and finite-difference normal + biome splat texture (`RGBA8_UNORM`) in compute shaders, transitioned via explicit `UAV -> SRV` barriers.
   - Renders 4 distinct `32x32` screen quadrants in a single Graphics command list using `RSSetViewports`, `RSSetScissorRects`, and 256-byte-aligned dynamic CBV ring offsets (4 distinct camera UV transforms, light directions, and color tints), plus 4 instanced prop markers (`SV_InstanceID`, including a seam-straddling instance at `[29..35, 29..35]`) sampling the compute-generated height and splat maps.
   - Verifies exact quadrant boundary isolation across all `252` seam pixels (zero scissor bleed) and all `4096/4096` pixels against the CPU reference (`max_lsb_err = 1` on RTX 4060 Ti, `0` on Lavapipe).

No `al-rhi` runtime source changes were needed: `R32_UINT` visibility buffer rendering with `SV_PrimitiveID`, GPU-written `ExecuteIndirect(Dispatch)` compute shading, `RWByteAddressBuffer` `groupshared` histogram atomics, 5-mip per-mip SRV/UAV bloom downsample and tent-upsample chains with UAV barriers, and single-command-list multi-viewport/scissor rendering with 256-byte dynamic CBV ring offsets and `SV_InstanceID` all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry795_visbuf_hdr_bloom_and_terrain_quads.rs`
- `docs/devlog/entries/0795_m14_rhi_visbuf_hdr_bloom_hist_terrain_quads.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry795_visbuf_material_classify_and_indirect_shade_dual_adapter` | PASS (`mat_counts=[492, 800, 940, 620], covered=2852/4096, pixels=4096/4096, exact=3976, max_lsb_err=1`) | PASS (`mat_counts=[492, 800, 940, 620], covered=2852/4096, pixels=4096/4096, exact=4084, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry795_hdr_bloom_pyramid_histogram_and_aces_tonemap_dual_adapter` | PASS (`hist=256/256, sum=4096, avg_lum=0.3566, adapted_exp=0.7524, halo=0.3286, shadow=0.0040, pixels=4096/4096, exact=3648, max_lsb_err=1`) | PASS (`hist=256/256, sum=4096, avg_lum=0.3566, adapted_exp=0.7524, halo=0.3286, shadow=0.0040, pixels=4096/4096, exact=4042, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry795_compute_terrain_splat_and_multi_viewport_instanced_dual_adapter` | PASS (`quadrants=4/4, seam_pixels=252, pixels=4096/4096, exact=3595, max_lsb_err=1`) | PASS (`quadrants=4/4, seam_pixels=252, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry795_visbuf_hdr_bloom_and_terrain_quads -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry795_visbuf_hdr_bloom_and_terrain_quads -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.21s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-795`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-795`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry795_visbuf_hdr_bloom_and_terrain_quads -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry795_visbuf_hdr_bloom_and_terrain_quads -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.06s`).
