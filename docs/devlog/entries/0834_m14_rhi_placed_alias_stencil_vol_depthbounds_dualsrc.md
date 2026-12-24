# Entry #834: M14 `al-rhi` Dual-Adapter Placed-Resource Heap Aliasing, Two-Sided Stencil Shadow Volumes + Depth Bounds Slab, and Dual-Source Subpixel Blending + Multi-Scissor Write Masks

**Date:** 2026-12-24
**Branch:** `entry834-m14-rhi-placed-alias-stencil-vol-depthbounds-dualsrc`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry834_placed_alias_stencil_vol_depthbounds_dualsrc.rs` to verify three AAA D3D12-on-Vulkan rendering techniques end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Placed-Resource Heap Aliasing & Transient Reuse (`entry834_placed_resource_heap_aliasing_and_transient_reuse_dual_adapter`):**
   - Allocates a single `65536`-byte device-local `VkDeviceMemory` heap (`CreateHeap`) and places three distinct transient resources at heap offset `0`: `TEX_A` (`64x64` `R8G8B8A8_UNORM` RTV), `TEX_B` (`64x64` `R32_FLOAT` compute UAV / pixel SRV), and `BUF_C` (`16384`-byte `RWStructuredBuffer<uint>`).
   - Executes a 4-phase transient render-graph reuse sequence in a single batch: Phase 1 renders a checker gradient into `TEX_A` and reads it back (`RB_A1`); Phase 2 issues `AliasingBarrier(TEX_A -> TEX_B)`, fills `TEX_B` via compute UAV, reads it back (`RB_B`), and samples `TEX_B` in a graphics pass into persistent `TEX_OUT` (`RB_OUT`); Phase 3 issues `AliasingBarrier(TEX_B -> BUF_C)` and writes 4096 packed hashes via compute UAV (`RB_C`); Phase 4 issues `AliasingBarrier(BUF_C -> TEX_A)`, clears and renders a distinct stripe pattern into `TEX_A` (`RB_A2`).
   - Verifies all 5 readbacks (`4096/4096` each) against exact CPU reference oracles (`max_b_err <= 5.36e-7`, `4096/4096` exact u32 hashes, `4096/4096` pixels overwritten between Phase 1 and Phase 4 with zero stale data) and strict zero-leak teardown including `destroy_heap`.

2. **Two-Sided Stencil Shadow Volumes & Hardware Depth Bounds Slab (`entry834_two_sided_stencil_shadow_volumes_and_depth_bounds_slab_dual_adapter`):**
   - Renders 3 scene depth terraces (`z = 0.20` near, `z = 0.50` mid, `z = 0.80` far) into a `64x64` `R8G8B8A8_UNORM` target + `D32_FLOAT_S8X24_UINT` depth-stencil target.
   - Extrudes two overlapping Z-pass shadow volumes with `CullMode::None`, `DepthWriteMask::Zero`, color writes masked off (`write_mask = 0`), and two-sided stencil (`FrontFace` `INCR_WRAP`, `BackFace` `DECR_WRAP`). Volume 1 cancels cleanly behind its back face on the far terrace (`stencil = 0`), while Volume 1 + Volume 2 overlap produces `stencil = 2`.
   - Shades lit (`stencil == 0`, `2576` pixels), single shadow (`stencil == 1`, `1360` pixels), and double-umbra overlap (`stencil == 2`, `160` pixels), then draws a full-height vertical accent stripe (`x in [44, 60)`) gated by hardware depth bounds testing (`SetDepthBounds { min: 0.40, max: 0.60 }`), accepting only the mid terrace (`384` pixels) and rejecting near + far terraces (`512` pixels).
   - Verifies all `4096/4096` pixels against the CPU oracle (`max_lsb <= 1` on RTX 4060 Ti, `0` on Lavapipe) and strict zero-leak teardown.

3. **Dual-Source Subpixel Blending, Selective Color Write Masks & Multi-Scissor UI Quadrants (`entry834_dual_source_subpixel_blend_color_masks_and_multi_scissor_dual_adapter`):**
   - Clears a `64x64` `R8G8B8A8_UNORM` target to a non-trivial RGBA backdrop, then runs Pass 1 across 4 vertical bands using dual-source subpixel blending (`SV_Target0` color + `SV_Target1` per-channel weights with `SRC1_COLOR` / `INV_SRC1_COLOR` and `SRC1_ALPHA` / `INV_SRC1_ALPHA`).
   - Pass 2 draws 4 fullscreen quads clipped by per-draw `SetScissors` quadrant rects with distinct selective RGBA color write masks (`R|G`, `G|B`, `R|A`, `B`), verifying zero scissor bleed across all `1792` margin pixels and exact preservation of unmasked channels across all `2304` quadrant pixels (`4096/4096` total, `max_lsb <= 1`) plus strict zero-leak teardown.

No `al-rhi` runtime source changes were needed: placed-resource heap aliasing across textures and buffers, two-sided stencil shadow volumes with `D32_FLOAT_S8X24_UINT` and hardware depth bounds testing, and dual-source subpixel blending with per-draw scissors and selective RGBA write masks all passed cleanly with zero leaks on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry834_placed_alias_stencil_vol_depthbounds_dualsrc.rs`
- `docs/devlog/entries/0834_m14_rhi_placed_alias_stencil_vol_depthbounds_dualsrc.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry834_placed_resource_heap_aliasing_and_transient_reuse_dual_adapter` | PASS (`heap_size=65536, phase1_A=4096/4096 lsb<=1, phase2_B=4096/4096 err=5.36e-7, phase2_out=4096/4096 lsb<=1, phase3_C=4096/4096 exact, phase4_A2=4096/4096 lsb<=1, a1_vs_a2_diffs=4096`) | PASS (`heap_size=65536, phase1_A=4096/4096 lsb<=0, phase2_B=4096/4096 err=5.96e-8, phase2_out=4096/4096 lsb<=0, phase3_C=4096/4096 exact, phase4_A2=4096/4096 lsb<=0, a1_vs_a2_diffs=4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry834_two_sided_stencil_shadow_volumes_and_depth_bounds_slab_dual_adapter` | PASS (`depth_bounds=true, lit=2576, shadow1=1360, shadow2=160, db_accepted=384, db_rejected=512, pixels=4096/4096 lsb<=1`) | PASS (`depth_bounds=true, lit=2576, shadow1=1360, shadow2=160, db_accepted=384, db_rejected=512, pixels=4096/4096 lsb<=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry834_dual_source_subpixel_blend_color_masks_and_multi_scissor_dual_adapter` | PASS (`dual_src_blend=true, unclipped_dualsrc=1792, masked_quads=2304, pixels=4096/4096 lsb<=1`) | PASS (`dual_src_blend=true, unclipped_dualsrc=1792, masked_quads=2304, pixels=4096/4096 lsb<=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --test entry834_placed_alias_stencil_vol_depthbounds_dualsrc --lib -j 4 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry834_placed_alias_stencil_vol_depthbounds_dualsrc -j 4 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.61s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry834_placed_alias_stencil_vol_depthbounds_dualsrc --lib -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry834_placed_alias_stencil_vol_depthbounds_dualsrc -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.50s`).
- **Policy & Devlog Checks:**
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-834`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-834`: passed.
