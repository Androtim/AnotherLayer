# Entry #916: M14 `al-rhi` Dual-Adapter Fractional-LOD Trilinear Mip Blending, Dual-Source Color Blending (`ONE`/`SRC1_COLOR` + `INV_SRC1_COLOR`), Parallel Prefix-Sum Scan + Scatter Compaction -> Graphics Verification, and Reverse-Z (`D32_FLOAT` Clear `0.0`, `GREATER`) + `COPY`-Queue Readback E2E

**Date:** 2027-01-01
**Branch:** `feat/entry916-m14-gpu-trilinear-dualsrc-scan-revz`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry916_trilinear_dualsrc_scan_revz_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Fractional-LOD Trilinear Mip Blending (`entry916_trilinear_fractional_lod_mip_blending_dual_adapter`):**
   - Uploads a 4-mip color-coded `32x32` `R8G8B8A8_UNORM` `Texture2D` (mip 0 red `[240, 20, 20, 255]`, mip 1 green `[20, 240, 20, 255]`, mip 2 blue `[20, 20, 240, 255]`, mip 3 yellow `[240, 240, 20, 255]`) via `CopyBufferToTexture` across mips `0..4`.
   - Samples the mip chain with `D3D12_FILTER_MIN_MAG_MIP_LINEAR` (`0x15`) at explicit fractional LODs (`0.0`, `0.5`, `1.0`, `1.5`, `2.0`, `2.5`) across 6 vertical strips in a `96x16` RTV.
   - Readback verifies all `1536/1536` pixels (`max_diff=0` on both adapters) match exact integer-mip colors and exact 50/50 linear blending between adjacent mips (`[130, 130, 20, 255]`, `[20, 130, 130, 255]`, `[130, 130, 130, 255]`), plus strict zero-leak teardown.

2. **Dual-Source Color Blending (`entry916_dual_source_color_blending_per_channel_dual_adapter`):**
   - Clears a `32x32` `R8G8B8A8_UNORM` RTV to `[0.80, 0.60, 0.40, 1.0]` and compiles a real HLSL `ps_6_0` shader outputting `SV_Target0` (`[0.20, 0.10, 0.05, 1.0]`) and `SV_Target1` (per-channel RGB coverage `[0.25, 0.50, 0.75, 1.0]`), exercising `al-rhi` SPIR-V dual-source output patching (`Location 0, Index 0/1`).
   - Draws the left half with `SrcBlend = ONE, DestBlend = INV_SRC1_COLOR` and the right half with `SrcBlend = SRC1_COLOR, DestBlend = INV_SRC1_COLOR`.
   - Readback verifies all `1024/1024` pixels (`max_diff=1` on both adapters) match exact independent per-channel blended R/G/B values, plus strict zero-leak teardown.

3. **Two-Pass Parallel Exclusive Prefix-Sum Scan + Scatter Compaction -> Graphics Visualization (`entry916_prefix_sum_scan_scatter_compaction_gfx_dual_adapter`):**
   - Uploads 128 deterministic `uint` items (51 active non-zero values and 77 inactive zeros).
   - Compute Pass 1 (`cs_6_0`, `[numthreads(128, 1, 1)]`) executes an up-sweep and down-sweep Blelloch exclusive prefix-sum scan in `groupshared uint s_scan[128]` with `GroupMemoryBarrierWithGroupSync()`, emitting 128 exclusive offsets plus the total compacted count at index 128.
   - Compute Pass 2 (`cs_6_0`) scatters active items into dense compacted positions using the scanned offsets, followed by Graphics Pass 3 (`vs_6_0` + `ps_6_0`) visualizing the compacted values into a `128x8` `R8G8B8A8_UNORM` RTV.
   - Readback verifies all 129 scanned offsets/total, all 128 compacted slots, and all `1024/1024` visualization pixels (`vis_max_diff=0` on both adapters) match the CPU reference exactly, plus strict zero-leak teardown.

4. **Reverse-Z Depth Testing + Timeline-Fence Handoff to `COPY` Queue Readback (`entry916_reverse_z_depth_greater_copy_queue_readback_dual_adapter`):**
   - Clears a `64x64` `R8G8B8A8_UNORM` RTV and a `64x64` `D32_FLOAT` DSV (`depth = 0.0`).
   - Draws 3 overlapping depth layers (`z = 0.25` mid, `z = 0.50` near, `z = 0.001` far) in scrambled order (`mid -> near -> far`) with `D3D12_COMPARISON_FUNC_GREATER` on the `Direct` queue and signals timeline fence value `1`.
   - Hands off via timeline fence wait `(fence, 1)` to `D3d12ExecQueueKind::Copy` (`submitted_queue_slot == 2`) to run `CopyTextureToBuffer` readback and signal `(fence, 2)`.
   - Readback verifies all `4096/4096` pixels (`near=256`, `mid=768`, `far=1280`, `bg=1792`, `max_diff=0` on both adapters) reflect clean near > mid > far occlusion, plus strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry916_trilinear_dualsrc_scan_revz_dual_adapter.rs`
- `docs/devlog/entries/0916_m14_rhi_trilinear_dualsrc_scan_revz_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry916_trilinear_fractional_lod_mip_blending_dual_adapter` | PASS (`pixels=1536/1536, max_diff=0, strips=[[240,20,20,255], [130,130,20,255], [20,240,20,255], [20,130,130,255], [20,20,240,255], [130,130,130,255]]`) | PASS (`pixels=1536/1536, max_diff=0, strips=[[240,20,20,255], [130,130,20,255], [20,240,20,255], [20,130,130,255], [20,20,240,255], [130,130,130,255]]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry916_dual_source_color_blending_per_channel_dual_adapter` | PASS (`pixels=1024/1024, max_diff=1, left_one_invsrc1=[204,102,39,255], right_src1_invsrc1=[166,89,35,255]`) | PASS (`pixels=1024/1024, max_diff=1, left_one_invsrc1=[204,102,39,255], right_src1_invsrc1=[166,89,36,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry916_prefix_sum_scan_scatter_compaction_gfx_dual_adapter` | PASS (`scanned=128, compacted=51, vis_pixels=1024/1024, vis_max_diff=0`) | PASS (`scanned=128, compacted=51, vis_pixels=1024/1024, vis_max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry916_reverse_z_depth_greater_copy_queue_readback_dual_adapter` | PASS (`pixels=4096/4096, near=256, mid=768, far=1280, bg=1792, copy_slot=2, fence=2, max_diff=0`) | PASS (`pixels=4096/4096, near=256, mid=768, far=1280, bg=1792, copy_slot=2, fence=2, max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry916_trilinear_dualsrc_scan_revz_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.70s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry916_trilinear_dualsrc_scan_revz_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.34s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
