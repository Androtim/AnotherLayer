# Entry #763: M14 `al-rhi` Dual-Adapter VRS Tier 1/Tier 2, Occlusion-Driven Predicated Rendering, MSAA Resolve Modes, and Pipeline Statistics + Timestamps

**Date:** 2026-12-23
**Branch:** `entry763-m14-rhi-vrs-predication-resolve-queries`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry763_vrs_predication_resolve_and_queries.rs` and fixed a real `al-rhi` query scheduling bug uncovered during GPU testing. The new suite verifies three major D3D12-on-Vulkan rendering features end-to-end across both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Variable Rate Shading (VRS) Tier 1 (`1x1`, `2x2`, `4x4`) and Tier 2 (`SetShadingRateImage`):** Uses a pixel shader that writes a high-frequency checkerboard while atomically counting total, left-half, and right-half fragment invocations into a UAV buffer (`InterlockedAdd`). On RTX 4060 Ti (`VK_KHR_fragment_shading_rate`), proves exact 4x (`4096 -> 1024`) and 16x (`4096 -> 256`) invocation reductions plus uniform coarse blocks for Tier 1, and proves `2560 = 2048 (1x1 left) + 512 (2x2 right)` for a Tier 2 shading-rate attachment (`16x16` texel tiles). On Lavapipe (which does not expose `VK_KHR_fragment_shading_rate`), verifies clean capability reporting and error-free `1x1` fallback (`4096` invocations).
2. **Predicated Rendering (`SetPredication` / `VK_EXT_conditional_rendering`) Driven by Occlusion Queries:** Renders an opaque depth blocker at `z = 0.25`, runs three exact `D3D12_QUERY_TYPE_OCCLUSION` queries (`0` occluded, `256` visible `16x16`, `128` visible `8x16`), resolves them into a GPU predicate buffer, and issues five tile draws testing both `EQUAL_ZERO` and `NOT_EQUAL_ZERO` on occluded and visible slots plus an unpredicated control draw. Verifies exact resolved sample counts and exact rendered vs skipped tile colors on both adapters.
3. **MSAA 4x Custom Resolve Modes + Sub-Rect `ResolveSubresourceRegion` + Pipeline Statistics + Calibrated Timestamps:** Renders 4x MSAA color and depth targets with distinct per-sample values via `SV_SampleIndex`, verifies full and sub-rect `AVERAGE` color resolves (`1024/1024` exact pixels, outside sentinel pixels untouched) and bit-exact depth resolves (`MIN = 0.125`, `MAX = 0.75`, `SAMPLE_ZERO = 0.25`, `AVERAGE = 0.40625`, and sub-rect `MIN` on RTX 4060 Ti; `SAMPLE_ZERO = 0.25` on Lavapipe where `depth_resolve = 0x1`). Also verifies GPU pipeline statistics for both a 2-triangle graphics quad (`IAV=6, IAP=2, VS=6, PS=1024, CS=0`) and a compute dispatch (`CS=512`), plus monotonic calibrated timestamps (`1 GHz`, 64 valid bits).

### Bug Fixed in `al-rhi`

- **Deferred `PIPELINE_STATISTICS` begin across open render passes (`crates/al-rhi/src/d3d12_vk_exec/timestamps.rs`, `crates/al-rhi/src/d3d12_vk_exec/submit.rs`):** Previously, calling `BeginQuery(PIPELINE_STATISTICS)` immediately after a graphics draw (while `al-rhi`'s lazy dynamic render pass was still open) started `vkCmdBeginQuery` eagerly inside the open render pass. If the next command was a compute `Dispatch`, closing the render pass prematurely ended and drained the active query before `vkCmdDispatch` executed, returning `CSInvocations = 0`. Deferring `PIPELINE_STATISTICS` begins until the next draw (flushing inside the open render pass if a draw follows) or compute dispatch (flushing outside the render pass right before `vkCmdDispatch`) fixed the bug cleanly on both adapters (`CSInvocations = 512`).

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry763_vrs_predication_resolve_and_queries.rs`
- `docs/devlog/entries/0763_m14_rhi_vrs_predication_resolve_queries.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry763_vrs_tier1_tier2_atomic_invocation_reduction` | PASS (`1x1=4096`, `2x2=1024` 0 block diffs, `4x4=256` 0 block diffs, Tier 2 `4x4` tiles `2560 = 2048 + 512`) | PASS (`vrs=false`, clean `1x1` fallback `4096` invocations, Tier 2 skipped cleanly) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry763_predication_occlusion_driven_culling` | PASS (`occ_counts=[0, 256, 128]`, Tiles A/D skipped, Tiles B/C/E exact red/green/blue) | PASS (`occ_counts=[0, 256, 128]`, Tiles A/D skipped, Tiles B/C/E exact red/green/blue) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry763_msaa_resolve_modes_pipeline_stats_and_timestamps` | PASS (`col_exact=1024/1024`, depth `min/max/s0/avg` + sub-rect bit-exact, `gfx=(6,2,6,1024,0)`, `cs=512`, `dt_total=68320.0 ns`) | PASS (`col_exact=1024/1024`, depth `s0` bit-exact, `gfx=(6,2,6,1024,0)`, `cs=512`, `dt_total=95490237.0 ns`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry763_vrs_predication_resolve_and_queries -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry763_vrs_predication_resolve_and_queries -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo test -p al-rhi --lib timestamps -j 2 -- --test-threads=1`: 5 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-763`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-763`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry763_vrs_predication_resolve_and_queries -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry763_vrs_predication_resolve_and_queries -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed.
