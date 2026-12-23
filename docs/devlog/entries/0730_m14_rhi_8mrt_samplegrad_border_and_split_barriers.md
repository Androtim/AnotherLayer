# Entry #730: M14 `al-rhi` Dual-Adapter Verification for Simultaneous 8-MRT Mixed Formats, `SampleGrad` + Border/Aniso Samplers, and Per-Mip Subresource + Split Barriers

**Date:** 2026-12-23
**Branch:** `entry730-m14-rhi-8mrt-samplegrad-border-and-split-barriers`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry730_8mrt_samplegrad_border_and_split_barriers.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed with exact pixel readbacks, zero teardown leaks, and zero defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry730_simultaneous_8mrt_mixed_formats`:** Bound all 8 color render targets simultaneously in a single graphics PSO (`R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, `R32_UINT`, `R16G16_FLOAT`, `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, `R8G8_UNORM`, `R32_FLOAT`), rendered a 4-quadrant fullscreen pass writing distinct analytical values to `SV_Target0..SV_Target7`, read back all 8 textures, and verified all `8192/8192` pixels exact across both adapters.
2. **`entry730_samplegrad_border_colors_and_aniso`:** Uploaded a 4-mip `R8G8B8A8_UNORM` texture (`16x16 -> 8x8 -> 4x4 -> 2x2`) with distinct solid colors per mip level (red, green, blue, yellow). Sampled all 4 mip levels using explicit `SampleGrad` gradients (`ddx`/`ddy`) through an `ANISOTROPIC` (`MaxAnisotropy = 16`) sampler, and sampled out-of-bounds UVs `(-0.5, 0.5)` and `(1.5, 0.5)` across all three border-color sampler modes (`TRANSPARENT_BLACK`, `OPAQUE_BLACK`, `OPAQUE_WHITE`). Verified `1280/1280` pixels exact on both adapters.
3. **`entry730_per_mip_subresource_and_split_barriers_downsample`:** Created a 4-mip `R8G8B8A8_UNORM` texture (`32x32 -> 16x16 -> 8x8 -> 4x4`), uploaded mip 0 with a multi-frequency pattern whose 2x2 box-filter averages are exact integers at every level, and ran a 3-pass mip-chain downsample (`mip 0 -> mip 1 -> mip 2 -> mip 3`) using independent per-mip enhanced subresource barriers (mip `k` in `SHADER_RESOURCE` while mip `k+1` is simultaneously in `RENDER_TARGET`) paired with `D3D12_BARRIER_SYNC_SPLIT` begin/end transitions. Read back all 4 mips and verified `1360/1360` pixels exact (`vk_barriers=25`) on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry730_8mrt_samplegrad_border_and_split_barriers.rs`
- `docs/devlog/entries/0730_m14_rhi_8mrt_samplegrad_border_and_split_barriers.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry730_simultaneous_8mrt_mixed_formats` | PASS (`8/8 MRTs`, `8192/8192` exact pixels) | PASS (`8/8 MRTs`, `8192/8192` exact pixels) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry730_samplegrad_border_colors_and_aniso` | PASS (`4/4` mips, `aniso=true max=16`, `3/3` border modes, `1280/1280` exact pixels) | PASS (`4/4` mips, `aniso=true max=16`, `3/3` border modes, `1280/1280` exact pixels) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry730_per_mip_subresource_and_split_barriers_downsample` | PASS (`4/4` mips, `1360/1360` exact pixels, `vk_barriers=25`) | PASS (`4/4` mips, `1360/1360` exact pixels, `vk_barriers=25`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (57.83s).
  - `cargo test -p al-rhi --test entry730_8mrt_samplegrad_border_and_split_barriers -- --nocapture --test-threads=1`: 3 passed, 0 failed (1.79s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (3m 56s).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry730_8mrt_samplegrad_border_and_split_barriers -- --nocapture --test-threads=1`: 3 passed, 0 failed (2.50s).
  - `cargo run -p xtask -- policy --root /mnt/d/AnotherLayer-wt-730`: passed.
  - `cargo run -p xtask -- devlog-check --root /mnt/d/AnotherLayer-wt-730`: passed.
