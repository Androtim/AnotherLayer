# Entry #859: M14 `al-rhi` Dual-Adapter VRS Tier 1/2, Hardware Tessellation Displacement, Conservative Raster + Multi-Draw ExecuteIndirect, and Issue #82 Teardown Order Fix

**Date:** 2027-01-01
**Branch:** `entry859-m14-rhi-vrs-conservative-tess-dxr-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84 and addresses GitHub issue #82 teardown ordering)

## Summary

Added `crates/al-rhi/tests/entry859_vrs_conservative_tess_indirect_dual_adapter.rs` covering three end-to-end D3D12-on-Vulkan graphics pipelines across both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), and fixed two out-of-order Vulkan handle teardown bugs found during the Issue #82 `al-rhi` Drop audit:

1. **Variable Rate Shading Tier 1 + Tier 2 Shading-Rate Image (`entry859_vrs_tier1_and_tier2_shading_rate_image_dual_adapter`):**
   - Renders a `64x64` `R8G8B8A8_UNORM` gradient + 1-pixel checkerboard scene through real HLSL (`vs_5_0` + `ps_5_0`) compiled to validated SPIR-V 1.5 across three passes:
     - Pass A (Tier-1 `1x1`): verifies exact pixel parity across all `4096/4096` pixels (`max_lsb_1x1 = 1` on RTX 4060 Ti, `0` on Lavapipe) and `0/1024` uniform `2x2` quads.
     - Pass B (Tier-1 `2x2`): on VRS-capable RTX 4060 Ti, verifies `1024/1024` uniform `2x2` coarse shading quads with preserved macro gradient; on Lavapipe (`fsr = false`), verifies clean capability-gated fallback.
     - Pass C (Tier-2 `R8_UINT` shading-rate image): dynamically queries `fragment_shading_rate_attachment_texel_size_limits()` (`16x16` tiles -> `4x4` `R8_UINT` attachment), encodes left half as `1x1` (`0x00`) and right half as `2x2` (`0x05`), binds via `SetShadingRateImage` + `OVERRIDE` combiner, and verifies `0/512` uniform quads on the fine left half vs `512/512` uniform quads on the coarse right half on RTX 4060 Ti (plus clean fallback on Lavapipe) and zero-leak teardown.

2. **Hardware Tessellation (`VS -> HS -> DS -> PS`) + Heightfield Displacement + Depth Test (`entry859_hardware_tessellation_displacement_depth_dual_adapter`):**
   - Renders a flat occluder plane at `z = 0.50` into `64x64` `R8G8B8A8_UNORM` + `D32_FLOAT`, followed by a 4-control-point quad patch (`D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST`) subdivided `8x8` in the Hull Shader (`OutputVertices 4`) and displaced along `z` by an analytic parabolic dome heightfield (`z = 0.75 - 0.50 * h`) in the Domain Shader (`Quads`, `SpacingEqual`, `VertexOrderCcw`).
   - Verifies exact dual-adapter pixel parity (`dome_px = 1112`, `plane_px = 2984`, `center = [130, 125, 253, 255]`, `corner = [38, 51, 76, 255]`, `interior_checked = 732`, `interior_max_diff = 8`) against the CPU reference and strict zero-leak teardown on both RTX 4060 Ti and Lavapipe.

3. **Conservative Rasterization + Multi-Draw `ExecuteIndirect` + Teardown Soak (`entry859_conservative_raster_multi_draw_indirect_teardown_soak_dual_adapter`):**
   - Part A: Sub-pixel triangle inside pixel `(20, 20)` avoiding center `(20.5, 20.5)` plus control triangle covering `(40, 40)`. On RTX 4060 Ti (`cons = true`), standard raster leaves `(20, 20)` uncovered (`[0, 0, 0, 255]`) while `OVERESTIMATE` conservative raster covers `(20, 20)` (`[255, 127, 0, 255]`). On Lavapipe (`cons = false`), capability gating runs cleanly without error.
   - Part B: Multi-draw `ExecuteIndirect` (`SetRootConstants` for VS + PS + `DrawIndexedInstanced`, 6 records at 64-byte stride clamped to `4` via `count_buf_id`), verifying 4 distinct colored tiles and 2 clamped black tiles on both adapters.
   - Part C: 16-iteration rapid create/submit/destroy lifecycle soak with placed heaps and transient render targets, plus a dedicated Issue #82 drop-order regression test dropping an executor with pending placed-resource destructions still queued against a live heap.

4. **Issue #82 `al-rhi` Drop/Teardown Order Audit & Fix (`crates/al-rhi/src/d3d12_vk_exec/memory.rs`, `crates/al-rhi/src/d3d12_vk_exec/mod.rs`):**
   - Audited `VulkanLoader`, `VulkanDevice`, `LiveVkSwapchain`, `D3d12VkExecutor`, and `ExternalVulkanPressure` `Drop` paths. Confirmed `VulkanLoader` (`OnceLock`) never calls `FreeLibrary(vulkan-1.dll)` or `dlclose(libvulkan.so.1)` while devices exist, so there is no use-after-dlclose in `al-rhi`.
   - Found and fixed two real Vulkan child-before-parent handle destruction order bugs in `D3d12VkExecutor`:
     - In `destroy_pending_resource_entry` (`memory.rs`), `entry.accel_structs` (`vkDestroyAccelerationStructureKHR`) was previously destroyed *after* `entry.buffer` and `entry.buffer_dedicated_mem` were destroyed/freed. Moved `vkDestroyAccelerationStructureKHR` to run first before backing buffer views, buffers, and memory.
     - In `impl Drop for D3d12VkExecutor` (`mod.rs`), `self.heaps` (`vkFreeMemory`) was previously freed *before* draining `self.pending_res_destroys`, which can hold placed `VkBuffer`/`VkImage` handles bound to those heaps. Moved `self.pending_res_destroys` draining ahead of `self.heaps` and `self.slab_pool` frees.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs`
- `crates/al-rhi/tests/entry859_vrs_conservative_tess_indirect_dual_adapter.rs`
- `docs/devlog/entries/0859_m14_rhi_vrs_conservative_tess_indirect_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry859_vrs_tier1_and_tier2_shading_rate_image_dual_adapter` | PASS (`max_lsb_1x1=1, quads 1x1=0/1024, 2x2=1024/1024, sri_left=0/512, sri_right=512/512, sri=4x4 tile=16x16`) | PASS (`fsr=false fallback, max_lsb_1x1=0, quads 1x1=0/1024, 2x2=0/1024, sri=4x4`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry859_hardware_tessellation_displacement_depth_dual_adapter` | PASS (`dome_px=1112, plane_px=2984, center=[130, 125, 253, 255], corner=[38, 51, 76, 255], interior=732, max_diff=8`) | PASS (`dome_px=1112, plane_px=2984, center=[130, 125, 253, 255], corner=[38, 51, 76, 255], interior=732, max_diff=8`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry859_conservative_raster_multi_draw_indirect_teardown_soak_dual_adapter` | PASS (`has_cons=true, std_subpx=[0, 0, 0, 255], cons_subpx=[255, 127, 0, 255], indirect_tiles=4/6, soak_iters=16`) | PASS (`has_cons=false fallback, indirect_tiles=4/6, soak_iters=16`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --lib --tests -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry859_vrs_conservative_tess_indirect_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`0.64s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-wsl-slot3`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry859_vrs_conservative_tess_indirect_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`0.28s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-859`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-859`: passed.
