# Entry #825: M14 `al-rhi` Dual-Adapter Omnidirectional Cubemap Point Shadows + 9-Tap PCF, HDR Bloom Mip Pyramid + Separable Blur + ACES, and 24-Instance `Texture2DArray` Independent-Blend MRT

**Date:** 2026-12-24
**Branch:** `entry825-m14-rhi-cubemap-shadow-hdr-bloom-pyramid-instanced-mrt`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry825_cubemap_shadow_hdr_bloom_instanced_mrt.rs` to verify three real-time AAA D3D12-on-Vulkan rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Omnidirectional Cubemap Point-Light Shadows + 9-Tap 3D PCF (`entry825_omnidirectional_cubemap_point_shadow_and_pcf_dual_adapter`):**
   - Graphics Passes 1..6 (`vs_5_0` depth-only) render all 6 faces (`+X, -X, +Y, -Y, +Z, -Z`) of a `64x64` `Texture2DArray` (`6` slices, `D32_FLOAT`) omnidirectional depth cubemap from 6 surrounding occluders around a central point light at `(0, 0, 0)`.
   - Graphics Pass 7 (`vs_5_0` + `ps_5_0`) binds the 6-face depth array as a `TextureCube` SRV and renders a lit 3D room (left/right/back walls, floor, ceiling, and visible occluder pillars) with 9-tap 3D tangent-space PCF filtering into `64x64` `R8G8B8A8_UNORM`.
   - Verifies real depth occlusion across all 6 cubemap faces (`[1376, 1376, 567, 784, 1550, 784]` occluded texels), clear shadowed vs lit separation across all 5 visible faces (`+X, -X, +Y, -Y, +Z`), `396` smooth PCF penumbra pixels, `4090/4096` matched pixels on RTX 4060 Ti (`4092/4096` on Lavapipe) with `3133/3133` interior match against the CPU ray-traced oracle, and zero-leak teardown.

2. **HDR Bloom Mip Pyramid + Separable Gaussian Blur + Progressive Tent Upsample + ACES (`entry825_hdr_bloom_mip_pyramid_separable_blur_and_aces_dual_adapter`):**
   - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) renders an HDR `64x64` `R16G16B16A16_FLOAT` scene with two bright `> 4.0` emissive emitters (warm gold `8.0` and cyan-blue `9.0`), a dim sub-threshold panel (`0.45`), and a dark background.
   - Compute Pass 2 (`cs_5_0`) runs bright-pass luminance thresholding into mip 0 of a 4-level `R16G16B16A16_FLOAT` bloom pyramid (`64x64` down to `8x8`), Passes 3..5 downsample 3 mip levels (`32x32`, `16x16`, `8x8`) via subresource `RWTexture2D` mip views, Passes 6..11 execute separable 5-tap horizontal and vertical Gaussian blur on mips `3, 2, 1`, and Passes 12..14 execute progressive 3x3 tent upsampling (`3->2->1->0`).
   - Graphics Pass 15 (`vs_5_0` + `ps_5_0`) composites HDR + bloom + radial vignette + ACES filmic tonemapping into `64x64` `R8G8B8A8_UNORM`.
   - Verifies HDR peaks `(8.0, 9.0)`, monotonic halo falloff (`11.16->2.32->0.56->0.13`), near-zero bloom on the dim panel (`0.0150`), `max_bloom_err=0.01562`, `4096/4096` tonemapped pixels (`max_lsb_err=1` on both adapters), and zero-leak teardown.

3. **24 Instanced Objects + 4-Slice `Texture2DArray` Material Atlas + Independent Blend MRT (`entry825_instanced_24_objects_material_array_and_independent_mrt_dual_adapter`):**
   - Uploads 24 per-instance descriptors (transforms, tint/alpha, emissive, material slice ID) in a `StructuredBuffer` plus a 4-slice `16x16` `Texture2DArray` (`R8G8B8A8_UNORM`) material atlas with distinct procedural patterns per slice.
   - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) executes a single `DrawIndexedInstanced` (`index_count=6, instance_count=24`) using `SV_InstanceID` to sample each instance's material slice and write dual MRT targets with independent blend states: MRT0 alpha-blended (`SRC_ALPHA / INV_SRC_ALPHA`) lit scene and MRT1 additive (`ONE / ONE`) emissive mask, including 4 overlapping instances verifying multi-layer blending on both targets simultaneously.
   - Verifies all `24/24` instances, all `4` material array slices, multi-layer alpha + additive accumulation, `4096/4096` pixels on both MRT0 and MRT1 (`max_lsb_err=1` on both adapters), and zero-leak teardown.

No `al-rhi` runtime source changes were needed: 6-slice `D32_FLOAT` depth-array rendering + `TextureCube` SRV sampling, multi-mip `R16G16B16A16_FLOAT` compute bloom pyramid + separable blur + tent upsampling, and `DrawIndexedInstanced` + `Texture2DArray` + dual-MRT independent blend states all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry825_cubemap_shadow_hdr_bloom_instanced_mrt.rs`
- `docs/devlog/entries/0825_m14_rhi_cubemap_shadow_hdr_bloom_pyramid_instanced_mrt.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry825_omnidirectional_cubemap_point_shadow_and_pcf_dual_adapter` | PASS (`face_occluded=[1376,1376,567,784,1550,784], pcf_penumbra=396, matched=4090/4096, interior=3133/3133`) | PASS (`face_occluded=[1376,1376,567,784,1550,784], pcf_penumbra=396, matched=4092/4096, interior=3133/3133`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry825_hdr_bloom_mip_pyramid_separable_blur_and_aces_dual_adapter` | PASS (`hdr_peaks=(8.0,9.0), halo=11.16->2.32->0.56->0.13, max_bloom_err=0.01562, pixels=4096/4096, exact=3296, max_lsb_err=1`) | PASS (`hdr_peaks=(8.0,9.0), halo=11.16->2.32->0.56->0.13, max_bloom_err=0.01562, pixels=4096/4096, exact=3637, max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry825_instanced_24_objects_material_array_and_independent_mrt_dual_adapter` | PASS (`instances=24/24, slices=4, mrt0=4096/4096 max_lsb_err=1, mrt1=4096/4096 max_lsb_err=1`) | PASS (`instances=24/24, slices=4, mrt0=4096/4096 max_lsb_err=1, mrt1=4096/4096 max_lsb_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --test entry825_cubemap_shadow_hdr_bloom_instanced_mrt --lib -j 4 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry825_cubemap_shadow_hdr_bloom_instanced_mrt -j 4 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.91s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry825_cubemap_shadow_hdr_bloom_instanced_mrt --lib -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry825_cubemap_shadow_hdr_bloom_instanced_mrt -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`0.25s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-825`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-825`: passed.
