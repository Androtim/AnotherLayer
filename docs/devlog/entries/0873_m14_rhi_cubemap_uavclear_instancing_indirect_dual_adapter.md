# Entry #873: M14 `al-rhi` Dual-Adapter CubeMap/Texture2DArray Layered Rendering, UAV Clear & Sub-Rect Copies, Instanced Step Rates + Base Offsets, and Compute Indirect Dispatch E2E

**Date:** 2027-01-01
**Branch:** `entry873-m14-rhi-cubemap-uavclear-instancing-indirect-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Fixed D3D12 `SV_VertexID` and `SV_InstanceID` base-offset lowering in `al-shader` (`sm5_spirv.rs`) and added `crates/al-rhi/tests/entry873_cubemap_uavclear_instancing_indirect_dual_adapter.rs` verifying four D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with capability-gated graceful skipping for headless CI and strict zero-leak teardown verification:

1. **SM5 `SV_VertexID` / `SV_InstanceID` Base-Offset Fix (`crates/al-shader/src/sm5_spirv.rs`):**
   - Previously, SM5 SPIR-V lowering read Vulkan `BuiltIn::VertexIndex` (`42`) and `BuiltIn::InstanceIndex` (`43`) directly for `SV_VertexID` and `SV_InstanceID`. Because Vulkan `VertexIndex` includes `BaseVertexLocation` / `StartVertexLocation` and `InstanceIndex` includes `StartInstanceLocation`, non-zero draw offsets leaked into shader IDs, diverging from D3D12 semantics where `SV_InstanceID` is always 0-based and `SV_VertexID` is the raw index value before adding `BaseVertexLocation`.
   - Updated `sm5_spirv.rs` to declare `OpCapability DrawParameters` (`4427`) alongside `BuiltIn::BaseVertex` (`4424`) and `BuiltIn::BaseInstance` (`4425`) whenever `SV_VertexID` or `SV_InstanceID` is used, subtracting `BaseVertex` from `VertexIndex` and `BaseInstance` from `InstanceIndex` (`OpISub`).

2. **Layered CubeMap (`6` faces) / Texture2DArray Rendering (`entry873_cubemap_tex2darray_layered_rendering_dual_adapter`):**
   - Creates a 6-slice `16x16` `R8G8B8A8_UNORM` cube-compatible `Texture2DArray` render target and renders all 6 distinct face colors in a single instanced draw via a geometry shader (`gs_5_0`) emitting `SV_RenderTargetArrayIndex` (`0..5`) into a 6-layer RTV.
   - Transitions the 6-slice texture to `PIXEL_SHADER_RESOURCE` and samples all 6 faces into a `64x64` output grid using both `TextureCube<float4>` (`y in 0..32`, 6 cardinal directions) and `Texture2DArray<float4>` (`y in 32..64`, 6 slice coordinates), verifying exact `4096/4096` pixel parity and zero-leak teardown.

3. **UAV Clear (`ClearUnorderedAccessViewUint` + `ClearUnorderedAccessViewFloat`) + Sub-Rect `CopyTextureRegion` & `CopyBufferRegion` (`entry873_uav_clear_and_subrect_copy_dual_adapter`):**
   - Clears a device-local `RWStructuredBuffer<uint>` using both uniform `FillBuffer` (`vkCmdFillBuffer` fast path) and distinct 4-component uint4 `FillBuffer` (staging fallback), runs a compute pass that increments cleared UAV dwords after a barrier, and overwrites targeted slices via non-zero-offset upload-to-device and device-to-device `CopyBufferRegion` (`512/512` exact byte parity).
   - Clears a `16x16` `R32G32B32A32_FLOAT` `RWTexture2D<float4>` (after entering `GENERAL` storage layout) with both full-image and sub-box `ClearTextureRegion`, overwrites an overlapping sub-rectangle via `CopyTextureToTextureRegion` with non-zero `src_offset` and `dst_offset`, and verifies exact bit-for-bit `256/256` texel (`4096/4096` byte) parity and zero-leak teardown.

4. **Multi-Stream Instanced Vertex Input (`InstanceDataStepRate = 1` & `2`) + Draw Offsets + `SV_InstanceID` / `SV_VertexID` (`entry873_instanced_vertex_step_rates_and_offsets_dual_adapter`):**
   - Binds 3 vertex streams (slot 0 per-vertex quad geometry preceded by 4 poison vertices, slot 1 per-instance screen origins with `step_rate = 1` preceded by 2 poison entries, and slot 2 per-instance pair colors with `step_rate = 2` preceded by 2 poison entries) plus an `R16_UINT` index buffer preceded by 6 poison indices.
   - Issues `DrawIndexedInstanced` with `BaseVertexLocation = 4`, `StartIndexLocation = 6`, and `StartInstanceLocation = 2`, while the vertex shader encodes 0-based `SV_InstanceID` and validates raw `SV_VertexID < 4`, verifying exact `4096/4096` pixel parity and zero-leak teardown.

5. **GPU-Driven Compute Indirect Dispatch (`DispatchIndirect`) Chained into Graphics Draw (`entry873_compute_indirect_dispatch_chained_graphics_dual_adapter`):**
   - Runs a producer compute shader writing `(4, 4, 1)` into a device-local indirect argument buffer, transitions `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`, executes a consumer compute shader via `DispatchIndirect` that populates a 96-vertex device-local structured vertex buffer (`16` colored `16x16` tiles), transitions `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, and renders directly via `SetVertexBuffers` + `DrawInstanced` with exact `4096/4096` pixel parity and zero-leak teardown.

## Files Changed

- `crates/al-shader/src/sm5_spirv.rs`
- `crates/al-rhi/tests/entry873_cubemap_uavclear_instancing_indirect_dual_adapter.rs`
- `docs/devlog/entries/0873_m14_rhi_cubemap_uavclear_instancing_indirect_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry873_cubemap_tex2darray_layered_rendering_dual_adapter` | PASS (`pixels=4096/4096, cube+array 6 faces`) | PASS (`pixels=4096/4096, cube+array 6 faces`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry873_uav_clear_and_subrect_copy_dual_adapter` | PASS (`buf=512/512B, tex=256/256 texels`) | PASS (`buf=512/512B, tex=256/256 texels`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry873_instanced_vertex_step_rates_and_offsets_dual_adapter` | PASS (`pixels=4096/4096, step_rate=1&2, base_vtx=4, first_idx=6, first_inst=2`) | PASS (`pixels=4096/4096, step_rate=1&2, base_vtx=4, first_idx=6, first_inst=2`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry873_compute_indirect_dispatch_chained_graphics_dual_adapter` | PASS (`pixels=4096/4096, dispatches=2, draws=1`) | PASS (`pixels=4096/4096, dispatches=2, draws=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo test -p al-shader --lib -j 3`: 295 passed, 0 failed (`1.91s`).
  - `cargo clippy -p al-rhi -p al-shader --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry873_cubemap_uavclear_instancing_indirect_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.74s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi -p al-shader --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry873_cubemap_uavclear_instancing_indirect_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.32s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-873`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-873`: passed.
