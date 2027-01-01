# Entry #862: M14 `al-rhi` Dual-Adapter Compute Frustum Culling ExecuteIndirect, 4x MSAA Color + Depth MIN/MAX Resolve, and Async Copy Queue Timeline Fence Dual-Source Blending

**Date:** 2027-01-01
**Branch:** `entry862-m14-rhi-indirect-cull-msaa-copy-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry862_indirect_cull_msaa_copy_dual_adapter.rs` covering three end-to-end D3D12-on-Vulkan GPU pipelines verified on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **GPU Compute Frustum Culling -> ExecuteIndirect Multi-Draw + Occlusion/Pipeline-Stats Query (`entry862_compute_frustum_cull_execute_indirect_queries_dual_adapter`):**
   - A `cs_5_0` compute shader tests 16 scene instances (arranged as a 4x4 grid of 16x16 tiles across a 64x64 `R8G8B8A8_UNORM` target) against 6 frustum planes (`-X, +X, -Y, +Y, -Z, +Z`). Ten instances lie inside all 6 planes, while six instances lie outside one plane each so every frustum plane actively culls.
   - Surviving threads atomically append (`InterlockedAdd`) 20-byte `DrawIndexedInstanced` indirect records into a device-local indirect argument buffer and increment the live surviving count in a device-local `count_buf_id`.
   - The graphics pass executes GPU-driven `DrawIndexedIndirect` with `count_buf_id` while recording `D3D12_QUERY_TYPE_OCCLUSION` and `D3D12_QUERY_TYPE_PIPELINE_STATISTICS` queries (alongside a compute pipeline-statistics query around the culling dispatch).
   - Verifies exact surviving count (`10/16`), exact occlusion sample count (`2560`), exact pipeline statistics (`CSInvocations=16`, `IAVertices=60`, `IAPrimitives=20`, `VSInvocations=40`, `PSInvocations=2560`), exact `4096/4096` pixel parity vs CPU reference, and strict zero-leak teardown on both adapters.

2. **4x MSAA Color Resolve + Depth MIN/MAX `ResolveSubresourceRegion` (`entry862_msaa4x_color_and_depth_minmax_resolve_dual_adapter`):**
   - Renders two intersecting angled triangles with opposing depth slopes into `64x64` 4x MSAA `R8G8B8A8_UNORM` + `D32_FLOAT` targets.
   - Resolves color (`AVERAGE` full-frame + `16x16` sub-rect `ResolveSubresourceRegion` with untouched sentinel verification) and depth (`MIN` and `MAX` via `ResolveSubresourceRegion` / `D3d12ExecResolveMode`), dumping resolved depth via a compute shader.
   - Verifies exact solid interiors (`solid_a=781`, `solid_b=903`, `solid_bg=2212`) and smooth antialiased edge transitions (`aa_edge_px=200`) matching identically across both RTX 4060 Ti and Lavapipe. On RTX 4060 Ti (`depth_resolve=0x2f`), verifies `depth_min <= depth_max` across all `4096/4096` pixels, `179` partial-coverage edge pixels with strict `depth_max - depth_min > 0.10`, and interior depth accuracy (`max_err=0.00452`) vs CPU analytic reference. On Lavapipe (`depth_resolve=0x1`, `SAMPLE_ZERO` only), depth MIN/MAX is cleanly capability-gated while MSAA color + sub-rect resolve passes with zero leaks.

3. **Dedicated Async Copy Queue Streaming Upload -> Timeline Fence Sync -> Graphics Dual-Source Blending (`entry862_async_copy_timeline_fence_dual_src_blend_dual_adapter`):**
   - Dedicated `D3d12ExecQueueKind::Copy` queue uploads a 3-mip `64x64` `R8G8B8A8_UNORM` texture (`64x64` mip 0, `32x32` mip 1, `16x16` mip 2) and signals timeline fence `F = 1`.
   - `D3d12ExecQueueKind::Direct` queue waits on `F = 1`, renders the mipmapped background (sampling mip 0 on top half, mip 1 on bottom-left, mip 2 on bottom-right), overlays two transparent quads using dual-source blending (`SRC1_COLOR / INV_SRC1_COLOR` and `ONE / INV_SRC1_COLOR` with `SV_Target0` + `SV_Target1`), reads back the `64x64` target, and signals `F = 2`.
   - Verifies exact timeline fence progression (`0 -> 1 -> 2`), exact `4096/4096` pixel accuracy vs CPU reference (`bg=2496`, `left_quad=800`, `right_quad=800`, `max_diff=1`), and strict zero-leak teardown on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry862_indirect_cull_msaa_copy_dual_adapter.rs`
- `docs/devlog/entries/0862_m14_rhi_indirect_cull_msaa_copy_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry862_compute_frustum_cull_execute_indirect_queries_dual_adapter` | PASS (`surviving=10/16, pixels=4096/4096, occ=2560, cs_inv=16, gfx=(IAV=60,IAP=20,VS=40,PS=2560)`) | PASS (`surviving=10/16, pixels=4096/4096, occ=2560, cs_inv=16, gfx=(IAV=60,IAP=20,VS=40,PS=2560)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry862_msaa4x_color_and_depth_minmax_resolve_dual_adapter` | PASS (`solid_a=781, solid_b=903, solid_bg=2212, aa_edge_px=200, depth_modes=(min=true,max=true), depth_edge_sep=179, interior_max_err=0.00452`) | PASS (`solid_a=781, solid_b=903, solid_bg=2212, aa_edge_px=200, depth_modes=(min=false,max=false) fallback`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry862_async_copy_timeline_fence_dual_src_blend_dual_adapter` | PASS (`fence=(0->1->2), pixels=4096/4096 (bg=2496, left_quad=800, right_quad=800), max_diff=1`) | PASS (`fence=(0->1->2), pixels=4096/4096 (bg=2496, left_quad=800, right_quad=800), max_diff=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --lib --tests -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry862_indirect_cull_msaa_copy_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`0.68s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-wsl-slot3`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry862_indirect_cull_msaa_copy_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 3 passed, 0 failed (`0.22s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-862`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-862`: passed.
