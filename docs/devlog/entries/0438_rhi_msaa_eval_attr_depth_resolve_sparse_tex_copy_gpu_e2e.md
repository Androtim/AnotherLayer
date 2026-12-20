# Entry #438: Live GPU E2E for MSAA Sample Queries and Attribute Evaluation, 4x Depth-Stencil Resolve Modes and Sub-Rect Regions, Sparse 2D Textures, and 32-Frame Timeline Ring Stress

- Date: 2026-12-20
- Branch: `entry438-rhi-msaa-eval-attr-depth-resolve-sparse-tex-copy-gpu-e2e` (base `79670e8`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0438_rhi_msaa_eval_attr_depth_resolve_sparse_tex_copy_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Audited `crates/al-rhi` for Entry #435 MSAA sample queries and attribute evaluation, MSAA 4x depth-stencil resolve modes and sub-rectangle regions, sparse 2D reserved textures, and multi-frame timeline ring retirement. Added a 4-test live GPU E2E suite in [entry438_msaa_eval_attr_depth_resolve_sparse_tex_copy_gpu_e2e.rs](../../../crates/al-rhi/tests/entry438_msaa_eval_attr_depth_resolve_sparse_tex_copy_gpu_e2e.rs) and verified it alongside `entry437_` and `entry434_` on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. No defects in `crates/al-rhi/src` were uncovered; all existing paths (`MsaaSpecConstant` `SpecId 0` binding on graphics and mesh pipelines, `VK_KHR_depth_stencil_resolve` with `d3d12_resolve_mode_to_vk` fallback, sparse 2D `vkQueueBindSparse` mapping and `copy_tile_mappings`, and timeline fence ring retirement) passed live hardware verification.

## Audit Notes

- `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`: `MsaaSpecConstant::for_shader` correctly inspects the pixel shader SPIR-V for `SpecId 0` (`OpSpecConstant` `u32`) and binds the active rasterization sample count on both traditional (`vs_6_6 -> ps_6_6`) and mesh (`ms_6_5 -> ps_6_6`) pipelines.
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs` and `ffi.rs`: `record_resolve_subresource_with_mode` runs dynamic rendering depth resolves using `VkPhysicalDeviceDepthStencilResolveProperties::supported_depth_resolve_modes`, and `d3d12_resolve_mode_to_vk` falls back cleanly to `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT` when an adapter does not advertise `Min`, `Max`, or `Average` (observed on Lavapipe `depth_modes=0x1`, versus RTX 4060 Ti `depth_modes=0x2f`).
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`: `create_reserved_resource`, `update_tile_mappings`, and `copy_tile_mappings` handle 2x2-tile sparse 2D `R8G8B8A8_UNORM` textures cleanly across partial mappings, null-tile reads, tile duplication via `CopyTextureToTextureRegion`, and unbind-before-swap heap remapping.

## Test Coverage

1. `entry438_msaa_sample_queries_and_eval_attr_ps_and_mesh_gpu_e2e`:
   - Compiles unmodified HLSL (`vs_6_6`, `ms_6_5`, `ps_6_6`, `cs_6_6`) calling `GetRenderTargetSampleCount()`, `GetRenderTargetSamplePosition(0..3)`, `Texture2DMS.GetSamplePosition(0..3)`, `EvaluateAttributeAtCentroid`, `EvaluateAttributeAtSample(0..3)`, and `EvaluateAttributeSnapped(attr, int2(-4, 4))`.
   - Verifies dynamic `SpecId 0` switching between `1x` and `4x` on the same `ps_6_6` SPIR-V, exact standard D3D12 4x MSAA sample offsets, and identical evaluated coordinates across `vs_6_6 -> ps_6_6` and `ms_6_5 -> ps_6_6` on both adapters (`ec=[3.5, 4.5]`, `esn=[3.25, 4.75]`, `es=[[3.375, 4.125], [3.875, 4.375], [3.125, 4.625], [3.625, 4.875]]`).
2. `entry438_msaa4x_depth_resolve_modes_and_subrect_region_gpu_e2e`:
   - Renders a sloped triangle into a 16x16 4x MSAA `D32_FLOAT` depth target and `R8G8B8A8_UNORM` color target with 256/256 pixels having distinct per-sample depths.
   - Verifies `Min`, `Max`, `Average`, and `SampleZero` hardware resolves on RTX 4060 Ti (`depth_modes=0x2f`), and `SampleZero` plus clean fallback behavior for `Min`/`Max`/`Average` on Lavapipe (`depth_modes=0x1`).
   - Verifies sub-rectangle depth resolve (`[4..12, 4..12]` with `0.95` preserved outside) and sub-rectangle color resolve (`src [2,3] -> dst [6,5]`, extent `[6,6]`, sentinel `[17, 34, 51, 255]` preserved outside) on both adapters.
3. `entry438_sparse_tex2d_partial_map_copy_remap_residency_gpu_e2e`:
   - Probes native sparse 2D tile shape (`128x128` on both adapters), creates a 256x256 (2x2-tile) sparse `R8G8B8A8_UNORM` texture plus two 2-tile device-local heaps.
   - Phase 1 maps checkerboard tiles `(0,0) -> (A,0)` and `(1,1) -> (A,1)` while leaving `(1,0)` and `(0,1)` unmapped, uploads distinct colors, confirms bit-exact tile-to-buffer round-trip and zero reads on unmapped tiles, and verifies `CheckAccessFullyMapped` residency (`1, 0, 0, 1`).
   - Phase 2 maps `(1,0) -> (B,0)`, copies `(0,0) -> (1,0)` via `CopyTextureToTextureRegion`, unbinds and swaps `(0,0) <-> (1,1)` on heap A, mirrors mappings to a second reserved texture via `copy_tile_mappings`, and verifies bit-exact readback and residency (`1, 1, 0, 1`) on both adapters.
4. `entry438_multiframe_timeline_ring_barrier_stress_32_frames_gpu_e2e`:
   - Queues 32 consecutive async frames alternating Compute (`cs_6_6` reading frame constants from distinct 256-byte offsets in one upload ring buffer) -> UAV/SRV barrier -> Graphics (`vs_6_6 -> ps_6_6`) -> 4x MSAA Resolve -> `CopyTextureToBuffer` with explicit timeline fence wait/signal chaining.
   - Confirms 32/32 bit-exact frames, full drain of pending queues (`pending_submits == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`), and steady slab and UBO counts from frame 4 through completion (RTX 4060 Ti: `max_pending=2`, `slabs=3`, `bytes=12582912`, `ubo_bufs=0`; Lavapipe: `max_pending=32`, `slabs=2`, `bytes=8388608`, `ubo_bufs=0`).

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `mesh=true`, `sample_rate=true`, `sparse_bind=true`, `sparse_img2d=true`, `shader_residency=true`, `depth_modes=0x2f`):
  - `entry438_`: **4 passed, 0 failed, 0 ignored** (0.77s)
  - `entry437_`: **4 passed, 0 failed, 0 ignored** (0.69s)
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.94s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `mesh=true`, `sample_rate=true`, `sparse_bind=true`, `sparse_img2d=true`, `shader_residency=true`, `depth_modes=0x1`):
  - `entry438_`: **4 passed, 0 failed, 0 ignored** (1.29s)
  - `entry437_`: **4 passed, 0 failed, 0 ignored** (0.36s)
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.60s)
- Scope check: only `crates/al-rhi/tests/entry438_msaa_eval_attr_depth_resolve_sparse_tex_copy_gpu_e2e.rs` and `docs/devlog/entries/0438_rhi_msaa_eval_attr_depth_resolve_sparse_tex_copy_gpu_e2e.md` added; zero changes outside allowed scope.
