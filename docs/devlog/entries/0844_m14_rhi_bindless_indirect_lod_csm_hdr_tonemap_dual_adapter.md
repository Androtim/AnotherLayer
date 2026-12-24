# Entry #844: M14 `al-rhi` Dual-Adapter GPU Multi-LOD `ExecuteIndirect` + Depth-Tested Shadows, 4-Cascade Slope-Bias Smooth-Blended PCF Shadows, and Compute Luminance Histogram + Auto-Exposure + ACES Tonemapping

**Date:** 2026-12-24
**Branch:** `entry844-m14-rhi-bindless-indirect-lod-csm-hdr-tonemap-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry844_bindless_lod_csm_hdr_tonemap_dual_adapter.rs` to verify three AAA multi-pass D3D12-on-Vulkan rendering pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **GPU-Driven Multi-LOD Instance Selection + Multi-Signature `ExecuteIndirect` with Depth-Tested Shadowed Geometry (`entry844_gpu_lod_selection_multi_sig_execute_indirect_shadowed_dual_adapter`):**
   - Runs a 3-pass compute pipeline (`cs_5_0`) over 16 scene instances: Pass 1 classifies instances by camera distance into 3 LOD buckets (`LOD0 < 20`, `LOD1 < 50`, `LOD2 < 100`, else culled) with `InterlockedAdd` bucket counting; Pass 2 runs an exclusive prefix sum over the 3 bucket counts and emits the surviving draw count (`12`) into the GPU indirect count buffer; Pass 3 scatters 52-byte multi-signature indirect records containing 4-word VS transform root constants, 4-word PS material root constants, and 20-byte `DrawIndexedInstanced` arguments selecting distinct LOD meshes from a shared vertex/index buffer.
   - Graphics Batch 2 renders a `64x64` `D32_FLOAT` shadow map, draws a depth occluder band (`z = 0.45`) into the `64x64` color + `D32_FLOAT` main target, and executes all surviving LOD draws via `D3d12ExecCommand::ExecuteIndirect` (`SetRootConstants` x2 + `DrawIndexedInstanced`, `count_buf_id`).
   - Verifies exact bucket counts (`[4, 4, 4]`), prefix-sum offsets (`[0, 4, 8]`), `draw_calls == 14`, all `4096/4096` pixels (`max_lsb <= 1`), and strict zero-leak teardown on both adapters.

2. **4-Cascade Directional Shadow Map (`Texture2DArray` `D32_FLOAT` with Slope-Scaled Depth Bias) + Receiver Pass with Smooth Cascade Selection & 3x3 Hardware PCF (`entry844_csm4_slope_bias_smooth_cascade_blend_pcf_dual_adapter`):**
   - Allocates a `64x64x4` `R32_TYPELESS` (`D32_FLOAT` DSV / `R32_FLOAT` SRV) 4-slice `Texture2DArray` shadow atlas and renders 4 depth-only cascade passes (slices `0..4`) with `depth_bias = 2` and `slope_scaled_depth_bias = 1.5` over sloped per-cascade occluders.
   - Runs a `64x64` receiver pass sampling the active cascade slice per depth band with hardware `SampleCmpLevelZero` 3x3 PCF and smooth linear blending across the 2-pixel transition seams between cascades `0->1`, `1->2`, and `2->3`.
   - Verifies lit, deep-shadow, and PCF penumbra pixels in all 4 cascade bands, smooth seam blending across all 3 boundaries, `4096/4096` pixels (`max_interior_lsb = 0`, `max_edge_lsb = 1`), and strict zero-leak teardown on both adapters.

3. **Compute 256-Bin Luminance Histogram (`groupshared` + Global Atomic) -> Auto-Exposure Adaptation -> ACES Filmic HDR-to-LDR Tone Mapping + sRGB Conversion (`entry844_compute_luminance_histogram_auto_exposure_aces_tonemap_dual_adapter`):**
   - Renders a `64x64` `R16G16B16A16_FLOAT` HDR scene spanning luminance `[0.0, 10.0+]` (including a black patch for bin 0, dark shadows, midtones, specular highlights, and an intense HDR sun disc).
   - Compute Pass 2 (`16x16` threadgroups) accumulates a 256-bin log2 luminance histogram in `groupshared` memory and merges into a global `RWStructuredBuffer<uint>` via `InterlockedAdd`.
   - Compute Pass 3 (`256x1x1`) performs a parallel `groupshared` tree reduction over non-zero bins to compute geometric-mean luminance (`0.3938`), target exposure (`0.4571`), and adapted exposure (`0.7285`).
   - Graphics Pass 4 applies adapted exposure, Narkowicz ACES Filmic tone mapping, and exact piecewise sRGB encoding into `64x64` `R8G8B8A8_UNORM`, verifying exact 256-bin histogram parity (`sum = 4096`, `bins = 7`), exposure values, all `4096/4096` pixels (`max_lsb = 1` on RTX 4060 Ti, `0` on Lavapipe), and strict zero-leak teardown.

No `al-rhi` runtime source changes were required: multi-signature `ExecuteIndirect` with dual-stage root constants and count buffers, 4-slice `Texture2DArray` slope-biased depth rendering with hardware PCF comparison sampling, and `R16G16B16A16_FLOAT` compute histogram + parallel reduction + ACES/sRGB tonemapping all passed cleanly with zero leaks on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry844_bindless_lod_csm_hdr_tonemap_dual_adapter.rs`
- `docs/devlog/entries/0844_m14_rhi_bindless_indirect_lod_csm_hdr_tonemap_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry844_gpu_lod_selection_multi_sig_execute_indirect_shadowed_dual_adapter` | PASS (`buckets=[4, 4, 4], offsets=[0, 4, 8], draws=14, lod_lit=[120, 200, 80], lod_shd=[160, 150, 80], occ_px=442, bg_px=2864, pixels=4096/4096, max_lsb=1`) | PASS (`buckets=[4, 4, 4], offsets=[0, 4, 8], draws=14, lod_lit=[120, 200, 80], lod_shd=[160, 150, 80], occ_px=442, bg_px=2864, pixels=4096/4096, max_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry844_csm4_slope_bias_smooth_cascade_blend_pcf_dual_adapter` | PASS (`lit=[644, 588, 588, 448], shd=[196, 252, 252, 448], penumbra=[56, 56, 56, 128], seams=[40, 48, 68], pixels=4096/4096, max_interior_lsb=0, max_edge_lsb=1`) | PASS (`lit=[644, 588, 588, 448], shd=[196, 252, 252, 448], penumbra=[56, 56, 56, 128], seams=[40, 48, 68], pixels=4096/4096, max_interior_lsb=0, max_edge_lsb=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry844_compute_luminance_histogram_auto_exposure_aces_tonemap_dual_adapter` | PASS (`hist_sum=4096, bins=7, avg_lum=0.3938, target_ev=0.4571, adapted_ev=0.7285, sun_px=[255, 255, 253, 255], pixels=4096/4096, max_lsb=1`) | PASS (`hist_sum=4096, bins=7, avg_lum=0.3938, target_ev=0.4571, adapted_ev=0.7285, sun_px=[255, 255, 253, 255], pixels=4096/4096, max_lsb=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --lib --test entry844_bindless_lod_csm_hdr_tonemap_dual_adapter -j 6 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry844_bindless_lod_csm_hdr_tonemap_dual_adapter -j 6 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`0.98s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --lib --test entry844_bindless_lod_csm_hdr_tonemap_dual_adapter -j 6 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry844_bindless_lod_csm_hdr_tonemap_dual_adapter -j 6 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`6.41s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-844`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-844`: passed.
