# Entry #679: M14 `al-rhi` Dual-Adapter Verification for Depth Bounds, Instanced Offsets (`SV_InstanceID` Fix), and `RWByteAddressBuffer` Atomics

## Summary

Added `crates/al-rhi/tests/entry679_depth_bounds_instancing_and_rwbyteaddress_atomics.rs` (advancing GitHub issue #84) and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`).

Running the instanced draw test on RTX 4060 Ti uncovered a real `SV_InstanceID` bug when `StartInstanceLocation` (`firstInstance`) is non-zero:

- **Bug found:** With `DrawIndexedInstanced(6, 8, 0, 4, 2)` (`StartInstanceLocation = 2`), cell 0 produced `R = 52` instead of `20` (off by `2 * 16 = 32`) because translated vertex shaders read Vulkan's `BuiltIn::InstanceIndex` (`43`) directly, which includes `firstInstance`, instead of D3D12's zero-based `SV_InstanceID` (`InstanceIndex - BaseInstance`). In addition, `VulkanDevice` did not enable `VkPhysicalDeviceVulkan11Features.shader_draw_parameters`.
- **Fix applied (strictly inside `crates/al-rhi/src/`):**
  - `crates/al-rhi/src/vulkan.rs`: Enabled `vk11_enable.shader_draw_parameters` from device features, tracked `shader_draw_parameters_enabled`, and exposed `VulkanDevice::supports_shader_draw_parameters()`.
  - `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`: Added `patch_spirv_vertex_instance_id_base_subtract()` (applied during vertex shader module creation when `shader_draw_parameters` is enabled). When a vertex shader reads `BuiltIn::InstanceIndex` (`43`) without `BuiltIn::BaseInstance` (`4425`), it declares `OpCapability DrawParameters` (and `SPV_KHR_shader_draw_parameters` for SPIR-V < 1.3), adds a `BuiltIn::BaseInstance` input variable matching the `InstanceIndex` pointer type, appends it to the vertex `OpEntryPoint` interface list, and rewrites each `OpLoad` in place to `OpISub(InstanceIndex, BaseInstance)`. Added unit test `instance_id_patch_tests::patches_vertex_instance_id_to_subtract_base_instance_and_is_idempotent` verifying `validate_spirv` and idempotence.

All three integration tests passed on both adapters with exact checks and zero leaks on teardown:

1. **Depth-bounds testing (`OMSetDepthBounds` / `DepthBoundsTestEnable`) and depth clip toggle (`DepthClipEnable`):** Pre-populated a `64x64` `D32_FLOAT` depth buffer with 4 vertical bands at depths `0.15, 0.35, 0.65, 0.85`. Tested `OMSetDepthBounds(0.25, 0.75)` (`wide_hits=[0, 1024, 1024, 0]`) and a dynamic update `OMSetDepthBounds(0.50, 0.75)` (`narrow_hits=[0, 0, 1024, 0]`), confirming untouched background in excluded bands. Both adapters reported `depth_bounds=true`, `depth_clamp=true`, and `depth_clip_enable=true`, and verified a far-plane quad at NDC `z = 1.25` is clipped with `DepthClipEnable = true` (`clipped_bg=4096`) and clamped/survives with `DepthClipEnable = false` (`clamped_hit=4096`).
2. **Instanced drawing (`SV_InstanceID`, `InstanceDataStepRate = 1` and `2`, `StartInstanceLocation = 2`, `BaseVertexLocation = 4`):** Rendered a `4x2` grid via `DrawIndexedInstanced(6, 8, 0, 4, 2)` across 3 vertex buffer slots with poisoned sentinels in skipped leading entries (`0..4` on slot 0, `0..2` on slots 1 and 2). After the `SV_InstanceID` fix, both adapters verified exact RGB values (`cell_px=1920`, `bg_px=2176`, `max_diff=0`).
3. **Compute `ByteAddressBuffer` / `RWByteAddressBuffer` (`Load4` / `Store4`, atomics, and `groupshared` reduction):** Uploaded `4,096` deterministic `u32` inputs, dispatched 16 workgroups of 256 threads performing `Load4` reads, 256-thread `groupshared` parallel reductions with `GroupMemoryBarrierWithGroupSync`, per-group `Store4` writes, global `InterlockedAdd` / `InterlockedMin` / `InterlockedMax`, and a CAS loop via `InterlockedCompareExchange` for global max-even (with global max forced odd `249999` vs max-even `249996`). Both adapters matched the CPU reference byte-exact (`sum=206807728 min=32 max=249999 max_even=249996 groups_checked=16`) with untouched trailing sentinels.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (also fixed an MSRV 1.80.0 clippy lint by using `bytes.len() % 4 != 0` instead of `is_multiple_of`).
  - `cargo test -p al-rhi --test entry679_depth_bounds_instancing_and_rwbyteaddress_atomics -- --nocapture`: 3 passed, 0 failed (1.32s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo test -p al-rhi --lib -q`: 306 passed, 0 failed (52.88s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed after formatting `entry679_depth_bounds_instancing_and_rwbyteaddress_atomics.rs`.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry679_depth_bounds_instancing_and_rwbyteaddress_atomics -- --nocapture`: 3 passed, 0 failed (0.42s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` on all three tests.
  - `cargo test -p al-rhi --lib instance_id_patch_tests -- --nocapture`: 1 passed, 0 failed (0.04s).
- **Policy & devlog checks:** Verified `xtask.exe policy` and `xtask.exe devlog-check` from `D:\AnotherLayer-wt-679`.
