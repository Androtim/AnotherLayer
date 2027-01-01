# Entry #900: M14 `al-rhi` Dual-Adapter GPU-Driven Indirect Indexed Instancing, 6-Face Mipped `TextureCube` `CopyTextureRegion`, Dual-Queue Async Compute <-> Direct Timeline Handshake, and Multi-Pass `OMSetStencilRef` Portal Masking + Depth Read-Only SRV E2E

**Date:** 2027-01-01
**Branch:** `feat/entry900-m14-gpu-indirect-cube-async-stencil`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry900_indirect_cube_async_stencil_dual_adapter.rs` verifying four real-world D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test, and fixed a real GPU-driven indirect draw bug uncovered in `crates/al-rhi/src/d3d12_vk_exec/submit.rs`:

1. **Bug Fix in `D3d12VkExecutor` (`crates/al-rhi/src/d3d12_vk_exec/submit.rs`):**
   - `D3d12ExecCommand::ExecuteIndirect` previously routed pure `[D3d12ExecIndirectArg::DrawIndexedInstanced]` signatures through `record_execute_indirect_multi_arg`, which requires a host-visible CPU-mappable argument buffer and rejected device-local GPU-written indirect buffers with `Unsupported("ExecuteIndirect multi-arg requires host-visible buffer")`.
   - Added the GPU-driven fast path for pure `[D3d12ExecIndirectArg::DrawIndexedInstanced]` (symmetric with the existing pure `[D3d12ExecIndirectArg::Dispatch]` path) in both primary command lists and secondary bundles, binding descriptors once and emitting native `record_draw_indexed_indirect` (`vkCmdDrawIndexedIndirect` / `vkCmdDrawIndexedIndirectCount`).

2. **GPU-Driven Indirect Indexed Instancing (`entry900_gpu_indirect_indexed_instancing_dual_adapter`):**
   - Dispatches a `cs_6_0` compute shader over 16 candidate instances, filtering 8 active entries, atomically incrementing `D3D12_DRAW_INDEXED_ARGUMENTS::InstanceCount` via `RWByteAddressBuffer::InterlockedAdd`, and writing compacted NDC rectangles and distinct RGB colors into a device-local `RWStructuredBuffer`.
   - Transitions the arguments buffer `UNORDERED_ACCESS -> INDIRECT_ARGUMENT` and instance buffer `UNORDERED_ACCESS -> NON_PIXEL_SHADER_RESOURCE`, then issues `ExecuteIndirect` (`[DrawIndexedInstanced]`) into a `64x64` `R8G8B8A8_UNORM` RTV.
   - Verifies exact `[6, 8, 0, 0, 0]` indirect arguments readback, `4096/4096` (`0 LSB`) pixel parity (`288` px per quad across all 8 distinct quads, `1792` background border px), zero dropped instances, and zero-leak teardown.

3. **6-Face Mipped `TextureCube` `CopyTextureRegion` (`entry900_mipped_texturecube_copy_6face_dual_adapter`):**
   - Uploads all 12 subresources (6 cube faces x 2 mip levels: `16x16` mip 0 and `8x8` mip 1) into a `TextureCube` via `CopyBufferToTexture` (`CopyTextureRegion`), with distinct per-face palettes, spatial `(x, y)` gradients, and distinct mip 0 vs mip 1 signatures.
   - Renders a `96x32` (`6x2` grid of `16x16` tiles) pass sampling all 6 cube face directions (`+X, -X, +Y, -Y, +Z, -Z`) at LOD `0.0` and LOD `1.0` via `TextureCube::SampleLevel`.
   - Verifies exact `3072/3072` (`0 LSB`) pixel parity, zero face-order swap, clean mip gradient separation, and zero-leak teardown.

4. **Dual-Queue Async Compute <-> Direct Timeline Handshake (`entry900_dual_queue_compute_direct_timeline_handshake_dual_adapter`):**
   - Creates a shared Vulkan timeline fence (`create_fence`) and executes a 3-stage cross-queue ping-pong (`COMPUTE` slot 1 -> `DIRECT` slot 0 -> `COMPUTE` slot 1):
     - Stage 1 (`COMPUTE`): Generates a `64x64` `R16G16B16A16_FLOAT` procedural normal/height texture and signals `fence = 1`.
     - Stage 2 (`DIRECT`): Waits on `fence = 1`, renders directional lit geometry sampling that texture into an RTV, and signals `fence = 2`.
     - Stage 3 (`COMPUTE`): Waits on `fence = 2`, runs a compute luminance and position-weighted checksum reduction pass over the rendered RTV into a storage buffer, copies both RTV and reduction buffer to readback, and signals `fence = 3`.
   - Verifies `fence >= 3`, `4096/4096` rendered RGB parity (`<= 1 LSB`) against the pure-Rust CPU reference, bit-exact (`0` delta) parity between GPU compute reduction and readback RGB sums/luma/checksum, and zero-leak teardown.

5. **Multi-Pass `OMSetStencilRef` Portal Masking + Depth Read-Only SRV (`entry900_stencil_portal_masking_depth_srv_dual_adapter`):**
   - Uses a `64x64` `D24_UNORM_S8_UINT` depth-stencil buffer (`ClearDsv(depth=1.0, stencil=0)`).
   - Pass A writes two disjoint portal masks (`color_write_mask = 0`, stencil `REPLACE`): Portal 1 (`ref = 1`, `z = 0.25`, `800` px) and Portal 2 (`ref = 2`, `z = 0.75`, `800` px).
   - Pass B renders two full-screen color passes with stencil `EQUAL` (`write_mask = 0`) using dynamic `SetStencilRef(1)` (orange) and `SetStencilRef(2)` (cyan).
   - Pass C transitions the DSV to read-only shader resource and samples it through an `R24_UNORM_X8_TYPELESS` `Texture2D<float>` SRV.
   - Verifies exact region counts (`p1=800, p2=800, bg=2496`), zero stencil bleed, `4096/4096` parity on both RTVs, and zero-leak teardown.

## Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry900_indirect_cube_async_stencil_dual_adapter.rs`
- `docs/devlog/entries/0900_m14_rhi_indirect_cube_async_stencil_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry900_gpu_indirect_indexed_instancing_dual_adapter` | PASS (`args=[6, 8, 0, 0, 0], tile_counts=[288; 8], bg=1792, mismatches=0`) | PASS (`args=[6, 8, 0, 0, 0], tile_counts=[288; 8], bg=1792, mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry900_mipped_texturecube_copy_6face_dual_adapter` | PASS (`faces=6, mips=2, pixels=3072/3072, mismatches=0`) | PASS (`faces=6, mips=2, pixels=3072/3072, mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry900_dual_queue_compute_direct_timeline_handshake_dual_adapter` | PASS (`slots=(1,0,1), fence=3, max_rgb_diff=1, gpu_red==rb_red`) | PASS (`slots=(1,0,1), fence=3, max_rgb_diff=1, gpu_red==rb_red`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry900_stencil_portal_masking_depth_srv_dual_adapter` | PASS (`p1=800, p2=800, bg=2496, portal_mismatches=0, depth_srv_mismatches=0`) | PASS (`p1=800, p2=800, bg=2496, portal_mismatches=0, depth_srv_mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry900_indirect_cube_async_stencil_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.86s`).
  - `cargo test -p al-rhi --lib -j 3`: 309 passed, 0 failed (`44.26s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry900_indirect_cube_async_stencil_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.61s`).
  - `cargo test -p al-rhi --lib -j 3`: 363 passed, 0 failed, 1 ignored (`7.27s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
