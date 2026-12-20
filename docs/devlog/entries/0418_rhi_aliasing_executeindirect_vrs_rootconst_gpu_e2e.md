# Entry #418: RHI Placed-Resource Aliasing, ExecuteIndirect, VRS Tier 1/2, and 256-Draw Root-Constant Stress (GPU E2E)

Date: 2026-12-20
Branch: `entry418-rhi-aliasing-executeindirect-vrs-rootconst-gpu-e2e`
Base: `f966b11`

## Summary

Audited and hardened four `crates/al-rhi` execution paths and verified them live on both `NVIDIA GeForce RTX 4060 Ti` (Windows) and `llvmpipe (LLVM 21.1.8, 256 bits)` (WSL Lavapipe) with a new suite at `crates/al-rhi/tests/entry418_aliasing_executeindirect_vrs_rootconst_gpu_e2e.rs`.

## Key Fixes in `crates/al-rhi`

1. **Placed-resource heap aliasing and aliasing barriers (`memory.rs`, `barriers.rs`, `submit.rs`)**:
   - Added `VK_IMAGE_CREATE_ALIAS_BIT` when creating placed images inside `create_committed_image_resource` so overlapping Vulkan memory bindings explicitly advertise aliasing semantics.
   - Tracked `memory_offset` and `memory_size` on `GpuImageRes` and `memory_size` on `GpuBufferRes`.
   - Fixed `D3d12ExecCommand::AliasingBarrier` to handle `(before, after)`, `(0, after)`, `(before, 0)`, and `(0, 0)` using exact range-overlap checks on `VkDeviceMemory` via `resolve_aliasing_targets`, so wildcard aliasing barriers invalidate overlapping aliases without resetting non-overlapping companion resources on the same heap.
   - Cleared `pending_write_stage2` / `pending_write_access2` on both image and buffer alias targets, discarded obsolete pending clears/discards before flushing live writes, reset aliased image layouts to `VK_IMAGE_LAYOUT_UNDEFINED` so subsequent `EnhancedBarriers` transitions (even with stale `layout_before`) cannot leak old layouts, and added explicit attachment, vertex attribute, and index read bits in `emit_global_rw_barrier_for_queue` for `Direct`.

2. **Indirect draw null count-buffer handling (`indirect.rs`)**:
   - Treated `count_buf_id: Some(0)` identically to `None` (`count_buf_id.filter(|&id| id != 0)`) in both `record_draw_indirect` and `record_draw_indexed_indirect` so a null resource ID never silently drops an indirect draw.

3. **Variable Rate Shading (VRS) Tier 2 attachment support (`vulkan.rs`, `ffi.rs`, `memory.rs`, `barriers.rs`, `pipelines.rs`, `types.rs`, `mod.rs`, `submit.rs`)**:
   - Exposed `fragment_shading_rate_attachment_texel_size_limits()` and `supports_fsr_attachment_format(vk_format)` on `VulkanDevice`, and added `VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR` for compatible non-RTV `VK_FORMAT_R8_UINT` (`DXGI_FORMAT_R8_UINT`) 2D images.
   - Added `VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR` to graphics pipelines when `attachmentFragmentShadingRate` is enabled.
   - Mapped `D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE` (`0x0100_0000`) to `VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR` in `barriers.rs` when FSR is supported.
   - Added `D3d12ExecCommand::SetShadingRateImage(Option<u64>)`, render-pass break handling, pre-pass layout transition, barrier-hoist stop guard, `resolve_shading_rate_texel_size`, and `VkRenderingFragmentShadingRateAttachmentInfoKHR` chaining on `VkRenderingInfo.p_next`.

## Test Fix During Cross-Adapter Run

- Mesa Lavapipe's strict SPIR-V validator caught a reused SSA result ID (`by` written by both `OpBitwiseAnd` and `OpShiftRightArithmetic`) in the test helper `build_fullscreen_vs_spv()`. Split it into `by_raw` and `by`; both adapters then passed 100%.

## Verification Results

Formatting and lint:
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS

Windows (`NVIDIA GeForce RTX 4060 Ti`):
- `entry412_hlsl_multiview_perprim_wave_subres_barriers_gpu_e2e`: `4 passed; 0 failed` (0.70s)
- `entry415_wavemultiprefix_bab_loadt_dxil_mesh_async_copy_gpu_e2e`: `4 passed; 0 failed` (0.77s)
- `entry418_aliasing_executeindirect_vrs_rootconst_gpu_e2e`: `4 passed; 0 failed` (10.35s)
  - Aliasing: `bound=5 fallback=0` (buffer <-> texture, `64x64 RGBA8` <-> `32x32 BGRA8` with stale `EnhancedBarriers` `layout_before` override, wildcard `after_id=0` keeping disjoint companion texture intact).
  - ExecuteIndirect: `count=0`, `count=2 < max_count=4`, `count=9 > max_count=3` clamping, `count_buf_id=Some(0)`, positive and negative `BaseVertexLocation` (`-2`, `+12`), `StartInstanceLocation`, and `DispatchIndirect` at non-zero offset `16`.
  - VRS caps: `tier1=true prim=true tier2=true non_trivial=true max_sz=[4, 4] texel_min=[16, 16] texel_max=[16, 16] max_aspect=1 r8_uint_fsr=true`.
  - VRS Tier 1 diffs: `1x1=(2048,2048) 1x2=(2048,0) 2x1_keep=(0,2048) 2x1_override=(2048,2048) 2x2=(0,0)`.
  - VRS Tier 2 diffs (`sri=4x4, tx=16x16`): `left_1x1=(1024,1024) right_2x2=(0,0)`.
  - 256-draw single-frame stress: 256/256 bit-exact output pixels across rotating 32-bit inline constants, 4 root CBVs, 8 texture SRVs, and 2 samplers.

WSL Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`):
- `entry412_hlsl_multiview_perprim_wave_subres_barriers_gpu_e2e`: `4 passed; 0 failed` (0.41s)
- `entry415_wavemultiprefix_bab_loadt_dxil_mesh_async_copy_gpu_e2e`: `4 passed; 0 failed` (0.54s)
- `entry418_aliasing_executeindirect_vrs_rootconst_gpu_e2e`: `4 passed; 0 failed` (0.15s)
  - Aliasing (`bound=5 fallback=0`), ExecuteIndirect, and 256/256 root-constant stress passed bit-exact.
  - VRS Tier 1/2 gracefully skipped via capability query (`tier1=false prim=false tier2=false ... VK_KHR_fragment_shading_rate unavailable`).
