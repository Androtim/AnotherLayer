# Entry #799: M14 `al-rhi` Dual-Adapter SSR Raymarch + Specular Composite, GPU Bitonic-Sorted Translucent Particles + Indirect Draw, and Multi-Slice Sub-Tile Atlas Streaming + UAV Uint/Float Clears

**Date:** 2026-12-24
**Branch:** `entry799-m14-rhi-ssr-bitonic-particles-atlas-uav-clear`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry799_ssr_bitonic_particles_and_atlas_clear.rs` to verify three modern GPU rendering and resource-management pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Screen-Space Reflections Raymarch + Fresnel Specular Composite (`entry799_ssr_depth_raymarch_and_fresnel_composite_dual_adapter`):**
   - Synthesizes a `64x64` G-buffer (`RGBA16F` scene radiance with 4 colored emissive vertical beacon bands on the wall, `R32_FLOAT` linear depth with floor + wall geometry, and `RGBA8_UNORM` normal/roughness with alternating mirror vs rough floor strips).
   - Runs a compute SSR raymarch pass (`cs_5_0`) marching screen-space rays from reflective floor pixels against the linear depth buffer with thickness testing and 4-step binary refinement, writing reflected wall radiance and hit coverage into an `RGBA16F` reflection buffer.
   - Runs a composite compute pass (`cs_5_0`) blending base radiance + Fresnel-weighted roughness-filtered reflection (1-tap sharp on mirror strips, 5-tap horizontal kernel on rough strips) with Reinhard tonemapping into `RGBA8_UNORM`.
   - Verifies exact reflection hit coverage (`2048/2048` floor pixels hit, `0/2048` wall pixels), strong mirror vs rough strip energy separation (`0.3197` vs `0.1381` on RTX 4060 Ti; `0.3198` vs `0.1382` on Lavapipe), `max_refl_err = 0.00000`, and all `4096/4096` final pixels against the CPU reference (`max_lsb_err = 1` on RTX 4060 Ti, `0` on Lavapipe).

2. **GPU Bitonic-Sorted Translucent Particles + Alpha Indirect Draw (`entry799_gpu_bitonic_sort_256_particles_and_alpha_indirect_draw_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) initializes and steps 256 overlapping translucent particles with distinct colors and scrambled depth keys in an `RWStructuredBuffer`, and writes `DrawInstanced` indirect draw arguments (`vertex_count=6, instance_count=256`).
   - Compute Pass 2 (`cs_5_0`) runs a full 36-stage GPU Bitonic Sort (`k=2..256`, `j=k/2..1`) using a 36-slot 256-byte-aligned CBV ring and explicit UAV barriers between every stage, sorting all 256 particles strictly back-to-front by depth key.
   - Graphics Pass renders all 256 sorted particles via `ExecuteIndirect` `DrawInstanced` (`DrawIndirect`) with order-dependent alpha blending (`SRC_ALPHA / INV_SRC_ALPHA`) into `64x64` `RGBA8_UNORM`.
   - Verifies `256/256` strictly sorted back-to-front depth keys and exact ID permutation in GPU readback plus all `4096/4096` order-dependent composited RGBA8 pixels against the CPU reference (`max_lsb_err = 1` on RTX 4060 Ti, `3` on Lavapipe across up to 16 overlapping 8-bit UNORM layers).

3. **Multi-Slice Sub-Tile Atlas Streaming + UAV Uint/Float Clears + 4-Frame Recycle (`entry799_atlas_subtile_streaming_uav_clears_and_4frame_recycle_dual_adapter`):**
   - Allocates a `64x64` 4-slice `Texture2DArray` (`3` mips: `64x64`, `32x32`, `16x16`), an `R32_UINT` UAV buffer, an `R32_UINT` UAV texture, and an `RGBA16F` UAV texture.
   - Exercises `ClearUnorderedAccessViewUint` (`FillBuffer` with a non-trivial 4-component uint pattern and `ClearTextureRegion` full + sub-rect uint clears) and `ClearUnorderedAccessViewFloat` (`ClearTextureRegion` full + sub-rect `RGBA16F` float clears) with exact readback verification.
   - Streams 16 distinct sub-tiles across all 4 slices and 3 mips via `CopyTextureRegion` (`CopyBufferToTexture` and `CopyTextureToTextureRegion`) with non-zero destination `(x, y, slice, mip)` offsets over 4 recycled command-allocator/fence frames, then samples all 4 slices and 3 mips in a Graphics pass into `64x64` `RGBA8_UNORM`.
   - Verifies exact UAV clear values, exact sub-tile placement across all 4 slices and 3 mips, and `4096/4096` bit-exact pixels (`max_lsb_err = 0`) on both adapters.

No `al-rhi` runtime source changes were needed: screen-space depth raymarching with binary refinement, 36-stage bitonic compute sorting with per-stage UAV barriers and indirect alpha-blended instanced drawing, `ClearUnorderedAccessViewUint`/`ClearUnorderedAccessViewFloat` full and sub-rect clears, and 4-frame recycled multi-slice/multi-mip sub-tile atlas streaming all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry799_ssr_bitonic_particles_and_atlas_clear.rs`
- `docs/devlog/entries/0799_m14_rhi_ssr_bitonic_particles_atlas_uav_clear.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry799_ssr_depth_raymarch_and_fresnel_composite_dual_adapter` | PASS (`floor_hits=2048/2048, wall_hits=0, mirror=0.3197, rough=0.1381, max_refl_err=0.00000, pixels=4096/4096, exact=3902, max_lsb_err=1`) | PASS (`floor_hits=2048/2048, wall_hits=0, mirror=0.3198, rough=0.1382, max_refl_err=0.00000, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry799_gpu_bitonic_sort_256_particles_and_alpha_indirect_draw_dual_adapter` | PASS (`sorted=256/256, stages=36, pixels=4096/4096, exact=1676, max_lsb_err=1`) | PASS (`sorted=256/256, stages=36, pixels=4096/4096, exact=1384, max_lsb_err=3`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry799_atlas_subtile_streaming_uav_clears_and_4frame_recycle_dual_adapter` | PASS (`uav_clears=exact, subtiles=16/16, frames=4, pixels=4096/4096, exact=4096, max_lsb_err=0`) | PASS (`uav_clears=exact, subtiles=16/16, frames=4, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry799_ssr_bitonic_particles_and_atlas_clear -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry799_ssr_bitonic_particles_and_atlas_clear -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-799`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-799`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry799_ssr_bitonic_particles_and_atlas_clear -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry799_ssr_bitonic_particles_and_atlas_clear -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.74s`).
