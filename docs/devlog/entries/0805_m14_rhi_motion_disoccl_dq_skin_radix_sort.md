# Entry #805: M14 `al-rhi` Dual-Adapter Half-Res Bilateral Upsample + Motion-Vector Disocclusion TAA, Dual-Quaternion Compute Skinning + Multi-Draw ExecuteIndirect, and 8-Pass 4-Bit GPU Radix Sort (512 KV Pairs)

**Date:** 2026-12-24
**Branch:** `entry805-m14-rhi-motion-disoccl-dq-skin-radix-sort`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry805_motion_taa_dq_skin_and_radix_sort.rs` to verify three modern GPU compute and graphics pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Half-Res Bilateral Upsample + Motion-Vector Disocclusion TAA (`entry805_halfres_bilateral_upsample_and_mv_disocclusion_taa_dual_adapter`):**
   - Synthesizes `64x64` full-res current depth (`R32_FLOAT`), current color (`RGBA8_UNORM`), `R16G16_FLOAT` motion vectors, `32x32` half-res lighting/AO (`R32_FLOAT`) + half-res depth (`R32_FLOAT`), and previous-frame color (`RGBA8_UNORM`) + depth (`R32_FLOAT`) with a moving foreground box that creates a 168-pixel disoccluded shadow edge and a 16-pixel stale white outlier patch.
   - Compute Pass 1 (`cs_5_0`) performs a depth-aware 2x2 bilateral upsample from `32x32 -> 64x64` (`R32_FLOAT`), preserving the foreground/background depth cliff without cross-edge bleed (`max_ao_err=0.000000`, `fg_min=0.900` vs `bg_max=0.302`).
   - Compute Pass 2 (`cs_5_0`) performs motion-vector reprojection, `3x3` neighborhood AABB history clamping, and depth-disocclusion rejection into `64x64` `RGBA8_UNORM`.
   - Verifies sharp depth-cliff preservation, zero ghosting across all `168` disoccluded pixels, active AABB clamping across all `16` outlier pixels, and `4096/4096` pixels against the CPU reference (`exact=3907, max_lsb_err=1` on RTX 4060 Ti; `exact=4096, max_lsb_err=0` on Lavapipe).

2. **Dual-Quaternion Compute Skinning + Multi-Draw ExecuteIndirect (`entry805_dual_quat_compute_skinning_and_multidraw_indirect_dual_adapter`):**
   - Compute Pass 1 (`cs_5_0`) skins 8 instanced articulated skeletal meshes (`128` vertices total, 4-bone dual-quaternion palettes with antipodal hemisphere sign checks + 4-bone blend weights) into a shared dynamic GPU vertex buffer transitioned `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, and writes 8 `DrawIndexedInstanced` indirect commands into an indirect argument buffer transitioned `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`.
   - Graphics Pass (`vs_5_0` + `ps_5_0`) executes all 8 skinned meshes in a single `DrawIndexedIndirect` (`ExecuteIndirect`) call with `D32_FLOAT` depth testing and per-mesh albedo plus directional lighting into `64x64` `RGBA8_UNORM`.
   - Verifies `128/128` skinned vertex positions and normals (`max_pos_err=0.000000`, `max_nrm_err=0.000000`), `8/8` indirect draw commands, full 8-tile rendered coverage (`covered=964`, `tile_hits=[134, 135, 133, 120, 102, 102, 115, 123]`), and `4096/4096` rendered pixels against the CPU reference (`exact=3996, max_interior_err=1, edge_snaps=0` on RTX 4060 Ti; `exact=4096, max_interior_err=0, edge_snaps=0` on Lavapipe).

3. **8-Pass 4-Bit GPU Radix Sort (512 KV Pairs) + Verification Visualization (`entry805_gpu_radix_sort_512_kv_pairs_and_viz_dual_adapter`):**
   - Initializes 512 scrambled 32-bit key-value pairs (`u32 key, u32 payload`) including `0x00000000`, `0xFFFFFFFF`, and 16 deliberate duplicate-key groups (`48` adjacent duplicate pairs) in an `RWStructuredBuffer`.
   - Executes an 8-pass 4-bit GPU Radix Sort (`32 bits / 4 bits = 8 passes`), each pass running per-tile `groupshared` histogram (`8x64` threads) -> 128-element Hillis-Steele exclusive prefix sum -> stable intra-tile scatter with explicit UAV barriers between ping-pong `RWStructuredBuffer`s.
   - Renders a `64x64` `RGBA8_UNORM` verification stripe from the sorted buffer and verifies `512/512` strictly ascending keys, `512/512` payload bijection, `48/48` stable duplicate-key pairs, and `4096/4096` visualization pixels against the CPU reference (`exact=3968, max_lsb_err=1` on RTX 4060 Ti; `exact=4096, max_lsb_err=0` on Lavapipe).

No `al-rhi` runtime source changes were needed: depth-aware bilateral upsampling with `R16G16_FLOAT` motion-vector disocclusion TAA, dual-quaternion compute skinning feeding a single multi-draw `DrawIndexedIndirect` pass via `UAV -> VERTEX_AND_CONSTANT_BUFFER` and `UAV -> INDIRECT_ARGUMENT`, and 8-pass ping-pong `groupshared` GPU radix sort all passed with strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry805_motion_taa_dq_skin_and_radix_sort.rs`
- `docs/devlog/entries/0805_m14_rhi_motion_disoccl_dq_skin_radix_sort.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry805_halfres_bilateral_upsample_and_mv_disocclusion_taa_dual_adapter` | PASS (`max_ao_err=0.000000, cliff=[0.900, 0.302], disoccl=168, clamped=16, pixels=4096/4096, exact=3907, max_lsb_err=1`) | PASS (`max_ao_err=0.000000, cliff=[0.900, 0.302], disoccl=168, clamped=16, pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry805_dual_quat_compute_skinning_and_multidraw_indirect_dual_adapter` | PASS (`verts=128/128, max_pos_err=0.000000, max_nrm_err=0.000000, indirect_cmds=8/8, covered=964, pixels=4096/4096, exact=3996, max_interior_err=1, edge_snaps=0`) | PASS (`verts=128/128, max_pos_err=0.000000, max_nrm_err=0.000000, indirect_cmds=8/8, covered=964, pixels=4096/4096, exact=4096, max_interior_err=0, edge_snaps=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry805_gpu_radix_sort_512_kv_pairs_and_viz_dual_adapter` | PASS (`sorted=512/512, bijection=512/512, stable_dups=48, viz_pixels=4096/4096, exact=3968, max_lsb_err=1`) | PASS (`sorted=512/512, bijection=512/512, stable_dups=48, viz_pixels=4096/4096, exact=4096, max_lsb_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry805_motion_taa_dq_skin_and_radix_sort -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry805_motion_taa_dq_skin_and_radix_sort -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`3.85s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-805`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-805`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry805_motion_taa_dq_skin_and_radix_sort -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry805_motion_taa_dq_skin_and_radix_sort -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.04s`).
