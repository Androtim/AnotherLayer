# Entry #458: Vertex Attribute Divisors (`VK_KHR`/`EXT_vertex_attribute_divisor`) and Live RTX 4060 Ti + WSL Lavapipe GPU E2E for 128-Texture Bindless Tables, Multi-Stream VBs, Dual-Plane Depth+Stencil SRVs, and Rasterizer Matrix

- Date: 2026-12-21
- Branch: `entry458-rhi-bindless128-multistream-vb-ds-planes-wireframe-gpu-e2e` (base `445ad80`)
- Scope: `crates/al-rhi/src/vulkan.rs`, `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`, `crates/al-rhi/src/d3d12_vk_exec/mod.rs`, `crates/al-rhi/tests/entry458_bindless128_multistream_vb_ds_planes_wireframe_gpu_e2e.rs`, and `docs/devlog/entries/0458_rhi_bindless128_multistream_vb_ds_planes_wireframe_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Audited `crates/al-rhi/src` across bindless descriptor sizing, multi-stream vertex input divisors, combined depth+stencil dual-plane image views, and rasterizer dynamic state, fixed a genuine missing vertex divisor implementation, and added a 4-test live GPU E2E suite in [entry458_bindless128_multistream_vb_ds_planes_wireframe_gpu_e2e.rs](../../../crates/al-rhi/tests/entry458_bindless128_multistream_vb_ds_planes_wireframe_gpu_e2e.rs):

### Fixes in `crates/al-rhi/src`

- **Per-instance vertex attribute divisors (`vulkan.rs`, `d3d12_vk_exec/pipelines.rs`, `d3d12_vk_exec/mod.rs`)**:
  - Previously, `build_vertex_input_descs` mapped `input_slot_class == 1` to `VK_VERTEX_INPUT_RATE_INSTANCE` and ignored `instance_data_step_rate` completely, so `step_rate > 1` and `step_rate == 0` slots advanced by `1` per instance.
  - Added `VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT`, `VkVertexInputBindingDivisorDescriptionEXT`, and `VkPipelineVertexInputDivisorStateCreateInfoEXT` (with compile-time size assertions) to `vulkan.rs`, querying and enabling `VK_KHR_vertex_attribute_divisor` (falling back to `VK_EXT_vertex_attribute_divisor`) plus Vulkan 1.4 support and exposing `supports_vertex_attribute_divisor()` / `supports_vertex_attribute_zero_divisor()`.
  - Added `build_vertex_input_descs_with_divisors` in `pipelines.rs` to emit deduplicated per-binding divisors for `step_rate > 1` and (when supported) `step_rate == 0`, chained onto `VkPipelineVertexInputStateCreateInfo::p_next` during both synchronous compilation and background PSO prewarm.
  - Extended `vertex_input_respects_per_instance_slot_class` in `d3d12_vk_exec/mod.rs` to verify deduplicated `step_rate=0/1/2` divisor output with and without zero-divisor support.

### 4-Test Live GPU E2E Suite

1. **128-texture + 16-sampler bindless tables (`entry458_bindless128_samplers16_nonuniform_all_stages_gpu_e2e`)**: Allocated 128 distinct 2x1 RGBA8 `Texture2D` SRVs and 16 distinct samplers (varying point/linear filter, `WRAP`/`MIRROR`/`CLAMP`/`BORDER` on U and V, and black/white border colors). Indexed dynamically with `NonUniformResourceIndex` across 4 stages (`cs_6_6`, `ps_6_6`, binary SM 6.6 DXIL `ms`, and binary SM 6.6 DXIL `lib` `RayGeneration`) and verified 4 UV probes per entry (`(0.25, 0.5)`, `(0.50, 0.5)`, `(1.75, 0.5)`, `(0.25, 1.75)`) for all 128 textures on both RTX 4060 Ti and WSL Mesa Lavapipe (zero descriptor corruption).
2. **Multi-stream vertex buffers (`entry458_multistream_vb_divisors_formats_offsets_gpu_e2e`)**: Bound 4 simultaneous vertex streams mixing `PER_VERTEX_DATA` (`step_rate=0`, `R32G32B32_FLOAT`) and `PER_INSTANCE_DATA` (`step_rate=1` `R8G8B8A8_UNORM`, `step_rate=2` `R16G16_SNORM`, `step_rate=2` / `step_rate=0` `R32_UINT`) with `BaseVertexLocation=3` and `StartInstanceLocation=1` across `DrawInstanced` and `DrawIndexedInstanced`. Verified exact per-instance color, signed normalized coordinates, integer tags, and `divisor=0` constant-at-`firstInstance` behavior per `VK_KHR_vertex_attribute_divisor` on both adapters.
3. **Combined Depth+Stencil dual-plane SRV sampling (`entry458_depth_stencil_dual_plane_srv_d24s8_d32s8_gpu_e2e`)**: Rendered 4 distinct `(depth, stencil)` strips into both `D24_UNORM_S8_UINT` and `D32_FLOAT_S8X24_UINT` targets, transitioned via `ResourceBarrier` (`DEPTH_WRITE` -> `ALL_SHADER_RESOURCE`), and simultaneously sampled both the Depth plane (`R24_UNORM_X8_TYPELESS` / `R32_FLOAT_X8X24_TYPELESS` via `Load` and `SampleLevel`) and the Stencil plane (`X24_TYPELESS_G8_UINT` / `X32_TYPELESS_G8X24_UINT` confirming `.g == stencil` and `.r == 0` under default `0x1688` swizzle) in both `cs_6_6` and `ps_6_6`. Audit confirmed `memory.rs`, `ffi.rs`, and `barriers.rs` handle dual-plane views and `DEPTH_STENCIL_READ_ONLY_OPTIMAL` transitions correctly with no code bugs found.
4. **Rasterizer state matrix (`entry458_rasterizer_matrix_wireframe_cull_winding_bias_multivp_gpu_e2e`)**: Verified Wireframe vs Solid (`solid=288`, `wire=70` with empty interior pixel), all 12 `(CullMode None/Front/Back) x (FrontCounterClockwise false/true) x (CCW/CW)` combinations, dynamic `SlopeScaledDepthBias` (negative pulls closer, positive pushes farther) and `DepthBiasClamp` (`-0.02` clamp blocks `+0.05` offset while unclamped `-1000` slope overrides it), and dynamic multi-viewport + scissor switching within a single render pass plus simultaneous 2-viewport `SV_ViewportArrayIndex` output.

## Notes

- In `entry458_bindless128`, `ms` and `lib` use binary SM 6.6 DXIL (`createHandleFromHeap` with `nonUniform=1`) because `al-shader`'s direct HLSL `dx12u_spirv` frontend for `ms_6_5`/`lib_6_5` does not yet parse `NonUniformResourceIndex`.
- On WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8`), combining `NonUniformResourceIndex` with a fragment `RWStructuredBuffer` store inside `ps_6_6` triggers a SIGSEGV inside the `llvmpipe-0` JIT thread (`cs_6_6`, `ms`, and `lib` all execute cleanly with UAV stores). Having `ps_6_6` output its 4 UV probes directly to 4 MRT `SV_Target0..3` RGBA8 targets verifies all 128 textures and 16 samplers across all 4 stages with zero skips on both adapters.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- `al_rhi::d3d12_vk_exec::tests::vertex_input_respects_per_instance_slot_class`: **1 passed, 0 failed** (`0.00s`)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `descIdx=true mesh=true rt=true wire=true dbClamp=true vbDiv=true vbZeroDiv=true multiVp=true vpIdx=true`):
  - `entry458_`: **4 passed, 0 failed, 0 ignored** (`0.66s`)
  - `entry455_`: **4 passed, 0 failed, 0 ignored** (`0.68s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `descIdx=true mesh=true rt=true wire=true dbClamp=true vbDiv=true vbZeroDiv=true multiVp=true vpIdx=true`):
  - `entry458_`: **4 passed, 0 failed, 0 ignored** (`0.20s`)
  - `entry455_`: **4 passed, 0 failed, 0 ignored** (`0.20s`)
