# Entry #753: M14 `al-rhi` Dual-Adapter Per-Sample MSAA Shading, Packed Vertex Formats + Strip Cuts + Rasterizer States, and Batched Multi-CommandList Execution + Exact Occlusion Queries

**Date:** 2026-12-23
**Branch:** `entry753-m14-rhi-msaa-sample-shading-packed-vb-multicl`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added first-class batched multi-command-list execution (`D3d12VkExecutor::execute_command_lists`, `execute_command_lists_on_queue`, and `execute_command_lists_on_queue_slices`) with strict D3D12 per-command-list pipeline/IA/RS/OM state isolation and sequential resource visibility in a single Vulkan submission, exposed `VulkanDevice::supports_occlusion_query_precise`, and added `crates/al-rhi/tests/entry753_msaa_sample_shading_packed_vb_multicl.rs`. All three dual-adapter integration tests executed with zero skips on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), passed every sample, vertex, rasterizer, multi-CL, and occlusion assertion, and tore down with zero leaks.

### Implementation & Tests Passed on Both Adapters

1. **Multi-CommandList Batched `ExecuteCommandLists` in `crates/al-rhi/`:**
   - Added `execute_command_lists`, `execute_command_lists_on_queue`, and `execute_command_lists_on_queue_slices` on `D3d12VkExecutor`, with `execute_batch_on_queue_slices` delegating directly to `&[commands]`.
   - Updated `record_command_lists` in `crates/al-rhi/src/d3d12_vk_exec/submit.rs` and `reset_batch_queries_before_pass` in `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs` to pre-reset queries across all command lists in the submission and enforce a full D3D12 command-list boundary reset between consecutive lists (closing open dynamic rendering passes, ending active outside-pass queries, flushing pending clears and split barriers, and resetting all per-CL IA/RS/OM/dynamic state and redundant-bind caches while preserving sequential image layout and buffer hazard tracking).
   - Made `VulkanDevice::supports_occlusion_query_precise` public in `crates/al-rhi/src/vulkan.rs`.
2. **`entry753_msaa_per_sample_shading_coverage_and_tex2dms_load`:**
   - Rendered a `32x32` 4x MSAA `R8G8B8A8_UNORM` target with `sample_shading_enable = true` (`min_sample_shading = 1.0`), writing distinct RGBA colors per `SV_SampleIndex` (`0..4`: red, green, blue, yellow) and masking out sample 3 in the right half (`x >= 16`) via `SV_Coverage = 0x7`.
   - Transitioned the 4x MSAA texture to `PIXEL_SHADER_RESOURCE` and resolved all 4 individual samples in a second pass via `Texture2DMS<float4>.Load(coord, sampleIdx)` into a `128x32` tiled output target, verifying all `4,096` sample pixels exact on both adapters.
3. **`entry753_packed_vertex_formats_strip_cut_and_rasterizer_states`:**
   - Packed 16-byte vertices mixing `R16G16_SNORM` (`POSITION`), `R16G16_FLOAT` (`TEXCOORD0`), `R10G10B10A2_UNORM` (`COLOR0`), and `R8G8B8A8_UNORM` (`COLOR1`) rendered with `D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP` and both 16-bit (`Cut0xFFFF` with `R16_UINT`) and 32-bit (`Cut0xFFFFFFFF` with `R32_UINT`) primitive restart cuts, verifying exact unpacked channels and zero bridge pixels across the strip-cut gap.
   - Verified `FrontCounterClockwise` (`false` vs `true`), `CULL_BACK`, `CULL_FRONT`, and `FILL_WIREFRAME` across 4 quadrants on a `64x64` target (confirming hollow interior and `70` rasterized wireframe edge pixels on both adapters).
4. **`entry753_batched_multi_cl_and_exact_occlusion_queries`:**
   - Executed `[cl_upload, cl_compute, cl_gfx_1, cl_gfx_2]` in a single `execute_command_lists` submission: `cl_upload` copies host data to a GPU buffer, `cl_compute` transforms it into an output buffer, `cl_gfx_1` draws to `RT_A` with a restrictive `[0..8, 0..8]` scissor, `TRIANGLESTRIP`, and non-default blend factor, and `cl_gfx_2` omits `SetScissors`/`SetTopology` to confirm clean D3D12 default state isolation while sampling both `RT_A` and the compute output buffer across all `1,024` pixels.
   - Executed 4 `D3D12_QUERY_TYPE_OCCLUSION` queries (visible `16x16` quad, fully occluded `16x16` quad, half-occluded `16x16` quad, and unoccluded `20x10` quad) and verified exact sample counts `[256, 0, 128, 200]` on both adapters.
5. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/src/vulkan.rs`
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/src/d3d12_vk_exec/timestamps.rs`
- `crates/al-rhi/tests/entry753_msaa_sample_shading_packed_vb_multicl.rs`
- `docs/devlog/entries/0753_m14_rhi_msaa_sample_shading_packed_vb_multicl.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry753_msaa_per_sample_shading_coverage_and_tex2dms_load` | PASS (`4,096/4,096` samples, `SV_Coverage=0x7` mask) | PASS (`4,096/4,096` samples, `SV_Coverage=0x7` mask) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry753_packed_vertex_formats_strip_cut_and_rasterizer_states` | PASS (4 packed formats, 16/32-bit strip cuts, CW/CCW/cull, wireframe `70` edge px) | PASS (4 packed formats, 16/32-bit strip cuts, CW/CCW/cull, wireframe `70` edge px) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry753_batched_multi_cl_and_exact_occlusion_queries` | PASS (4-CL `ExecuteCommandLists`, occlusion `[256, 0, 128, 200]`) | PASS (4-CL `ExecuteCommandLists`, occlusion `[256, 0, 128, 200]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry753_msaa_sample_shading_packed_vb_multicl -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-753`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-753`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry753_msaa_sample_shading_packed_vb_multicl -- --nocapture --test-threads=1`: 3 passed, 0 failed.
