# Entry #951: M14 `al-rhi` Dual-Adapter 4x MSAA Karis HDR Resolve vs `ResolveSubresource`, LDS Prefix-Sum Compaction + `ExecuteIndirect` (`BaseVertexLocation`/`StartIndexLocation`), `R11G11B10_FLOAT` + `R16G16_FLOAT` MRT Compute Tone-Map, and 3-Queue 4-Frame Pipelined Terrain Ring E2E

**Date:** 2027-01-01
**Branch:** `feat/entry951-m14-gpu-msaa-scan-r11g11b10-3queue`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry951_msaa_scan_r11g11b10_3queue_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test.

### End-to-End Tests

1. **4x MSAA Custom HDR Tone-Mapped Resolve (`Texture2DMS<float4>.Load(pos, sampleIdx)` vs Hardware `ResolveSubresource`) (`entry951_msaa4x_hdr_karis_resolve_vs_hw_resolve_dual_adapter`):**
   - Renders a high-contrast HDR diagonal edge (`(6.0, 5.0, 4.0)` bright triangle against `(0.1, 0.1, 0.1)` dark background) into a `32x32` 4x MSAA `DXGI_FORMAT_R16G16B16A16_FLOAT` render target.
   - Runs hardware `ResolveSubresource` into a single-sample `R16G16B16A16_FLOAT` target, a custom pixel shader Karis-weighted/Reinhard per-sample resolve via `Texture2DMS<float4, 4>.Load(coord, s)` into a second `R16G16B16A16_FLOAT` target, and a custom compute shader resolve reading the exact same `Texture2DMS<float4, 4>` to dump all 4 raw samples plus the Karis/Reinhard result.
   - Readback confirms hardware `ResolveSubresource` matches the CPU linear box average across all `1024/1024` pixels, both custom PS and CS resolves match the CPU Karis-weighted/Reinhard reference across all `1024/1024` pixels, all `32` partial-coverage diagonal edge pixels show strong HDR firefly suppression (`hw_box.r - custom_karis.r` up to `2.055`), and strict zero-leak teardown.

2. **Compute LDS Prefix-Sum Stream Compaction + `ExecuteIndirect` `DrawIndexedInstanced` with Non-Zero `BaseVertexLocation` & `StartIndexLocation` (`entry951_lds_prefix_sum_compaction_execute_indirect_dual_adapter`):**
   - Compute pass evaluates a 64-element predicate mask on an `8x8` object grid, runs a `groupshared` exclusive prefix sum (`GroupMemoryBarrierWithGroupSync`), compacts the `28` surviving object IDs in ascending order, and writes `D3D12_DRAW_INDEXED_ARGUMENTS` (`[3, 28, 7, 5, 0]`) with non-zero `StartIndexLocation = 7` and `BaseVertexLocation = 5`.
   - Vertex and index buffers include leading poison entries (`0..5` vertices and `0..7` indices) so honoring both offsets is strictly required for valid geometry.
   - Graphics pass renders ONLY the surviving triangles via `ExecuteIndirect` (`DrawIndexedInstanced`) into a `64x64` `R8G8B8A8_UNORM` target.
   - Readback verifies exact indirect arguments (`[3, 28, 7, 5, 0]`), exact compacted survivor IDs (`28/28`), exact rendered pixels (`420` triangle pixels, `3676` background pixels, `0` mismatches), and strict zero-leak teardown.

3. **`R11G11B10_FLOAT` Unsigned HDR Render Target + `R16G16_FLOAT` Motion-Vector MRT + Compute Tone-Map Readback (`entry951_r11g11b10f_hdr_r16g16f_motion_mrt_compute_tonemap_dual_adapter`):**
   - Renders simultaneously to MRT0 `DXGI_FORMAT_R11G11B10_FLOAT` (HDR values spanning `0.0..8.0`) and MRT1 `DXGI_FORMAT_R16G16_FLOAT` (signed velocity vectors spanning `-2.0..+2.0` on X and Y).
   - Transitions both targets to SRV and composites them in a compute shader (Reinhard HDR tone-mapping modulated by velocity magnitude and signed direction) into a `32x32` `DXGI_FORMAT_R8G8B8A8_UNORM` UAV texture.
   - Readback verifies raw `R11G11B10_FLOAT` packed HDR decoding (`max_hdr=7.875`, `max_hdr_err=0.0312`), raw signed `R16G16_FLOAT` motion vectors (`-1.94..1.94` on both axes, `max_vel_err=0.00000`), tight `R8G8B8A8_UNORM` composite accuracy (`max_out_lsb <= 1`), and strict zero-leak teardown.

4. **3-Queue Pipelined Multi-Frame Ring (COPY -> COMPUTE -> DIRECT across 4 Consecutive Frames in Flight) (`entry951_3queue_pipelined_4frame_ring_terrain_dual_adapter`):**
   - Allocates a 4-frame ring of upload parameter buffers, GPU parameter buffers, `32x32` `R32_FLOAT` procedural terrain heightfields, `32x32` `R8G8B8A8_UNORM` shaded targets, and readback buffers, coordinated across 3 explicit Vulkan timeline fences (`FENCE_COPY`, `FENCE_COMPUTE`, `FENCE_DIRECT`).
   - Submits all 4 frames pipelined in flight (`COPY[f] -> COMPUTE[f] -> DIRECT[f]`, non-blocking for frames `0..3` and synchronizing at `FENCE_DIRECT = 4`).
   - Readback verifies every frame matches its CPU analytical terrain-shading reference across all `1024/1024` pixels (`max_lsb_err <= 1`), all 6 frame pairs produce distinct animated outputs (`min_pair_diff_px >= 994/1024`), and strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry951_msaa_scan_r11g11b10_3queue_dual_adapter.rs`
- `docs/devlog/entries/0951_m14_rhi_msaa_scan_r11g11b10_3queue_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry951_msaa4x_hdr_karis_resolve_vs_hw_resolve_dual_adapter` | PASS (`edge_px=32`, `bright=496`, `dark=496`, `max_edge_suppression=2.055`, `max_err=(hw=0.00079, ps=0.00195, cs=0.00000)`) | PASS (`edge_px=32`, `bright=496`, `dark=496`, `max_edge_suppression=2.053`, `max_err=(hw=0.00116, ps=0.00391, cs=0.00000)`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry951_lds_prefix_sum_compaction_execute_indirect_dual_adapter` | PASS (`survivors=28/64`, `args=[3, 28, 7, 5, 0]`, `tri_px=420`, `bg_px=3676`, `mismatches=0`) | PASS (`survivors=28/64`, `args=[3, 28, 7, 5, 0]`, `tri_px=420`, `bg_px=3676`, `mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry951_r11g11b10f_hdr_r16g16f_motion_mrt_compute_tonemap_dual_adapter` | PASS (`max_hdr=7.875`, `max_hdr_err=0.0312`, `vel=-1.94..1.94`, `max_vel_err=0.00000`, `max_out_lsb=1`) | PASS (`max_hdr=7.875`, `max_hdr_err=0.0312`, `vel=-1.94..1.94`, `max_vel_err=0.00000`, `max_out_lsb=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry951_3queue_pipelined_4frame_ring_terrain_dual_adapter` | PASS (`4 frames pipelined`, `3 timeline fences`, `max_lsb_err=1`, `min_pair_diff_px=994/1024`) | PASS (`4 frames pipelined`, `3 timeline fences`, `max_lsb_err=0`, `min_pair_diff_px=996/1024`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry951_msaa_scan_r11g11b10_3queue_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.56s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry951_msaa_scan_r11g11b10_3queue_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.36s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
