# Entry #781: M14 `al-rhi` Dual-Adapter 4-Cascade CSM PCF, GPU Frustum-Cull Indirect Compaction, and 10-Step Ping-Pong Sim

**Date:** 2026-12-24
**Branch:** `entry781-m14-rhi-csm4-pcf-gpu-cull-compact-pingpong-sim`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry781_csm4_pcf_gpu_cull_and_pingpong_sim.rs` to verify three core 3D rendering GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **4-Cascade Shadow Map (`Texture2DArray` `D32_FLOAT` Depth-Only Passes) + Hardware `SampleCmpLevelZero` 3x3 PCF Receiver Pass:**
   - Creates a `32x32x4` `R32_TYPELESS` 4-slice `Texture2DArray` shadow atlas, clears all 4 slices to `1.0`, and renders 4 depth-only occluder passes (`dsv_format = D32_FLOAT`, constant depth bias `2`, slope-scaled depth bias `1.0`) with distinct horizontal shadow footprints per slice (`c0: [0, 0.25]`, `c1: [0, 0.50]`, `c2: [0, 0.75]`, `c3: [0.25, 0.75]`).
   - Transitions the shadow atlas from `DEPTH_WRITE` to `PIXEL_SHADER_RESOURCE` and renders a `64x64` receiver divided into 4 horizontal cascade bands, sampling all 4 slices through `Texture2DArray<float>::SampleCmpLevelZero` with a hardware `LESS_EQUAL` linear comparison sampler in a 3x3 PCF kernel.
   - Verifies exact deep-shadow (`R=0`), full-light (`R=255`), and identical 3x3 PCF penumbra ramps across all 4 cascade boundaries (`[64, 106, 149, 191, 234]` on `c0`/`c1`/`c2`, and dual-edge `[191, 149, 106, 64, 21, 64, 106, 149, 191, 234]` on `c3`) on both adapters.
2. **GPU-Driven Frustum Culling + Atomic Stream Compaction -> `ExecuteIndirect` `DrawIndexedIndirect` with `CountBuffer`:**
   - Uploads 64 object bounding spheres (24 scattered inside a 6-plane frustum and 40 outside across all 6 planes) plus 64 tile quads covering an `8x8` grid (`64x64` render target).
   - Runs a compute frustum culler (`cs_5_0`) that tests every sphere against all 6 planes and compacts visible `DrawIndexedInstanced` records via `InterlockedAdd` into a device-local indirect argument buffer and GPU draw count buffer.
   - Executes `DrawIndexedIndirect` with `count_buf_id = Some(COUNT_BUF)` (`max_count = 64`), proving exact GPU visible count (`24/64`) and bit-exact pixel coverage (`1536` visible tile pixels + `2560` untouched background pixels = `4096/4096`) on both adapters.
3. **10-Step Double-Buffered Compute Particle Advection Ping-Pong + `R32_UINT` Atomic Density Splatting + Graphics Visualization:**
   - Runs 10 sequential deterministic compute advection steps for 256 particles on a toroidal `32x32` grid, alternating `Buffer A <-> Buffer B` with explicit UAV barriers between every step.
   - Clears a `32x32` `R32_UINT` storage texture, splats final particle positions via `InterlockedAdd` on `RWTexture2D<uint>` with intentional 2-way, 3-way, and 4-way atomic contention, transitions to `PIXEL_SHADER_RESOURCE`, and renders a 5-band false-color graphics visualization pass.
   - Verifies exact particle mass conservation (`256/256`), `195/1024` occupied cells, `max_cell_density = 4`, bit-exact `1024/1024` density texels against the CPU reference, bit-exact `1024/1024` visualization pixels, and zero leaked slabs, bytes, or pending destructions on teardown.

No extra `al-rhi` source changes were needed: 4-slice `Texture2DArray` depth-only passes with depth bias, `SampleCmpLevelZero` 3x3 PCF over `Texture2DArray`, compute stream compaction into `DrawIndexedIndirect` with `CountBuffer`, 10-step UAV ping-pong barriers, and `R32_UINT` storage-image `InterlockedAdd` -> SRV visualization all passed identically on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry781_csm4_pcf_gpu_cull_and_pingpong_sim.rs`
- `docs/devlog/entries/0781_m14_rhi_csm4_pcf_gpu_cull_compact_pingpong_sim.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry781_csm4_tex2d_array_pcf_3x3_dual_adapter` | PASS (`c0..c2=(s=0,l=255,pen=[64,106,149,191,234]) c3=(s=0,l=255,pen=[191,149,106,64,21,64,106,149,191,234])`) | PASS (`c0..c2=(s=0,l=255,pen=[64,106,149,191,234]) c3=(s=0,l=255,pen=[191,149,106,64,21,64,106,149,191,234])`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry781_gpu_frustum_cull_compact_indirect_count_dual_adapter` | PASS (`visible_count=24/64, visible_px=1536, culled_px=2560, 4096/4096 bit-exact`) | PASS (`visible_count=24/64, visible_px=1536, culled_px=2560, 4096/4096 bit-exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry781_pingpong_10step_advection_atomic_splat_viz_dual_adapter` | PASS (`mass=256/256, occupied_cells=195/1024, max_cell_density=4, 1024/1024 density + 1024/1024 viz bit-exact`) | PASS (`mass=256/256, occupied_cells=195/1024, max_cell_density=4, 1024/1024 density + 1024/1024 viz bit-exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry781_csm4_pcf_gpu_cull_and_pingpong_sim -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry781_csm4_pcf_gpu_cull_and_pingpong_sim -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.35s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-781`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-781`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry781_csm4_pcf_gpu_cull_and_pingpong_sim -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry781_csm4_pcf_gpu_cull_and_pingpong_sim -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`3.31s`).
