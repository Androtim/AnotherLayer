# Entry #408: Live RTX 4060 Ti + WSL Lavapipe GPU E2E for Compute Struct Sysvals, Nested Struct I/O, 4-Mip GenerateMips, and Dynamic Descriptor/Upload Ring Stress

- Date: 2026-12-20
- Branch: `entry408-rhi-compute-struct-nested-io-mipchain-gpu-e2e` (base `454bd74`)
- Scope: `crates/al-rhi/tests/entry408_compute_struct_nested_io_mipchain_gpu_e2e.rs` and `docs/devlog/entries/0408_rhi_compute_struct_nested_io_mipchain_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Audited `crates/al-rhi/src/d3d12_vk_exec/` (`submit.rs`, `descriptors.rs`, `memory.rs`, and `barriers.rs`) for simultaneous per-mip SRV/UAV transitions, view caching, descriptor-set caching, and inline constant buffer ring rotation, then added a 4-test live GPU E2E suite verified on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`). No `al-rhi` runtime bugs were triggered on either adapter; every test passed with exact readbacks.

## Audit Findings

1. **Simultaneous SRV (mip `N`) + UAV (mip `N+1`) dispatch transitions (`submit.rs`, `barriers.rs`, `descriptors.rs`)**:
   - Confirmed `bind_compute_pso_and_descriptors` collects storage-image IDs first into `uav_ids_scratch` and skips those IDs in `srv_ids_scratch`, transitioning the texture to `VK_IMAGE_LAYOUT_GENERAL` with `COMPUTE_SHADER_BIT` and `SHADER_READ_BIT | SHADER_WRITE_BIT`.
   - Confirmed `srv_image_layout_for_res` returns `VK_IMAGE_LAYOUT_GENERAL` whenever `img.current_layout` is `GENERAL`, so both the mip `N` SRV descriptor and mip `N+1` UAV descriptor match the live image layout in both non-array and descriptor-array paths.
   - Confirmed `mark_compute_uav_writes` records `pending_write_stage2 = COMPUTE_SHADER_BIT` and `pending_write_access2 = SHADER_WRITE_BIT`, so the next mip dispatch emits a `GENERAL -> GENERAL` memory barrier via `queue_image_transition_into_batch` and clears `last_cmp_dset_key`.
   - Noted one future hardening item: `GpuImageRes` tracks a single whole-image `current_layout` (`barriers.rs:1388-1400` only updates it when `barrier_covers_full_image` returns true). Partial-subresource `EnhancedBarriers` therefore leave `current_layout` unchanged before `bind_compute_pso_and_descriptors` promotes the whole image to `GENERAL`. Both adapters passed cleanly; Khronos validation layers were not installed on this host (no `C:\VulkanSDK`, no WSL `VkLayer_khronos_validation.json`).
2. **Per-mip image view caching (`memory.rs`)**:
   - Confirmed `get_or_create_srv_view_for_id` uses `(base_mip, level_count)` from `(most_detailed_mip, mip_levels)` in `ImageViewKey`.
   - Confirmed `get_or_create_storage_image_view_for_id` passes `level_count = 1` and `base_mip = mip_slice` through `get_or_create_aspect_layered_view_with_dev`.
3. **Descriptor caching and inline upload ring (`descriptors.rs`, `memory.rs`)**:
   - Confirmed `ResolvedDescInfo::Image` includes `image_layout`, preventing `BatchDsetCache` from aliasing a `SHADER_READ_ONLY_OPTIMAL` descriptor set against a `GENERAL` descriptor set, and `last_cmp_dset_key` / `last_gfx_dset_key` are cleared whenever barriers flush.
   - Confirmed `alloc_inline_ubo_slice` allocates 256-byte-aligned slices from 1 MiB host-visible coherent chunks (`inline_ubo_active_chunks`), giving every distinct inline constant update a unique buffer offset inside `ResolvedDescInfo::Buffer`.
4. **Follow-up note for `al-shader` (untouched in this entry)**:
   - Read-only inspection of `crates/al-shader/src/hlsl/dx12u_spirv.rs` (lines 1973-1974 and 2162-2163) showed `ms_6_5` starts both `next_vert_loc` and `next_prim_loc` at `0`, while `ps_6_5` does not decorate non-builtin primitive inputs with `PerPrimitiveEXT`. Testing nested `VertOut` (whole-struct, sub-struct, and leaf writes) alongside nested `PrimOut` carrying `SV_CullPrimitive` produces a valid interface and passed on both RTX 4060 Ti and Lavapipe; custom non-builtin `PerPrimitiveEXT` pixel inputs can be handled in a follow-up `al-shader` change.

## New Live GPU E2E Suite

Added [entry408_compute_struct_nested_io_mipchain_gpu_e2e.rs](../../../crates/al-rhi/tests/entry408_compute_struct_nested_io_mipchain_gpu_e2e.rs) (4 tests, HLSL compiled at runtime via `al-shader` + `spv_opt` and validated pre-opt and post-opt):

1. `entry408_compute_spirv_cross_struct_sysvals_gpu_e2e`: Runs both the exact unmodified SPIRV-Cross compute struct pattern (`struct SPIRV_Cross_Input { uint3 gl_GlobalInvocationID : SV_DispatchThreadID; }`) and a 3-level nested struct combining `SV_DispatchThreadID`, `SV_GroupID`, `SV_GroupThreadID`, `SV_GroupIndex`, duplicate `SV_DispatchThreadID`, an empty struct, and a scalar `SV_GroupIndex` across `Dispatch(3, 2, 1)` (`[numthreads(4, 2, 1)]`), verifying all 48 thread outputs for both shaders.
2. `entry408_nested_struct_io_vs_gs_ms_as_ps_gpu_e2e`: Verifies exact pixel readbacks for 3-level nested structs across `VS -> PS` (with flat `uint` tag), `GS -> PS` (modifying nested leaf values inside `TriangleStream<GsOut>`), and `AS + MS -> PS` (nested struct sysval params in `as_6_5` and `ms_6_5`, whole-struct `verts[0] = v0`, sub-struct `verts[1].mid.leaf = leaf_col`, leaf `verts[2].mid.leaf.color = final_c`, and a fullscreen poison triangle culled by nested `prims[2].meta.cull = true`).
3. `entry408_generate_mips_4level_single_tex_srv_uav_gpu_e2e`: Runs a single-texture 4-mip (`16x16 -> 8x8 -> 4x4 -> 2x2`) `RGBA8_UNORM` box-filter `GenerateMips` chain using `SPIRV_Cross_Input`, reading mip `N` as SRV and writing mip `N+1` as UAV in the same texture inside one command batch, tested with both legacy UAV barriers and per-mip `EnhancedBarriers`. Verifies exact 2x2 box-filter averages on every texel of mips 1, 2, and 3.
4. `entry408_dynamic_descriptor_and_upload_ring_stress_gpu_e2e`: Executes 4 consecutive batches of 16 rapid interleaved compute dispatches and graphics draws (64 compute + 64 graphics total), rotating 8 distinct textures, 4 updated constant buffers, and 16 unique `InlineConstants` payloads per batch into distinct structured-buffer slots and 2D array render-target slices, verifying zero cross-dispatch corruption or stale data.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `gs=true`, `mesh=true`, `task=true`, Windows GNU `1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `entry408_`: **4 passed, 0 failed, 0 skipped** (0.88s)
  - `entry405_` regression: **4 passed, 0 failed, 0 skipped** (0.87s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `gs=true`, `mesh=true`, `task=true`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry408_`: **4 passed, 0 failed, 0 skipped** (0.61s)
  - `entry405_` regression: **4 passed, 0 failed, 0 skipped** (0.29s)
- Formatting, lint, and policy checks:
  - `cargo fmt -p al-rhi -- --check`: PASS
  - `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
  - Policy check: zero em dashes and zero banned words in added files.
