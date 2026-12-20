# Entry #450: Live RTX 4060 Ti and WSL Lavapipe GPU E2E for `CheckAccessFullyMapped`, SM 6.6 Quad and Derivative Parity, Binary DXIL Eval/Quad Ops, and Multi-Feature Indirect/MSAA/Timestamp Stress

- Date: 2026-12-21
- Branch: `entry450-rhi-checkaccess-quad-derivs-dxil-eval-layerbench-build4-check` (base `70c574d`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0450_rhi_checkaccess_quad_derivs_dxil_eval_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry450_checkaccess_quad_derivs_dxil_eval_gpu_e2e.rs](../../../crates/al-rhi/tests/entry450_checkaccess_quad_derivs_dxil_eval_gpu_e2e.rs) validating Entry #449's `CheckAccessFullyMapped`, SM 6.6 quad and derivative intrinsics, binary DXIL `quadOp`/`quadReadLaneAt`/`checkAccessFullyMapped`/`texture2DMSGetSamplePosition`/multi-row `eval*` lowering, and a combined `DispatchIndirectCounted` + `DrawIndexedIndirect` + 4x MSAA `ResolveSubresource` + `CopyTextureToBuffer` + 64-bit timestamp `QueryHeap` batch. Also upgraded Entry #444 Test 2 to exercise real `CheckAccessFullyMapped` on `ms_6_5` and `lib_6_5` directly (removing the pre-#449 workaround stub), and added `VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR` querying (`mesh_and_task_shader_derivatives`) in [vulkan.rs](../../../crates/al-rhi/src/vulkan.rs) after live RTX 4060 Ti testing caught that NVIDIA reports `computeDerivativeGroupQuads = true` alongside `meshAndTaskShaderDerivatives = false` (`VUID-RuntimeSpirv-meshAndTaskShaderDerivatives-10153`). All 16 tests across `entry450_`, `entry447_`, `entry444_`, and `entry441_` passed on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**.

## Changes

1. **`meshAndTaskShaderDerivatives` capability query (`crates/al-rhi/src/vulkan.rs`)**:
   - Added `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR` (`1_000_511_000`) and `VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR`.
   - Chained it into `inspect_physical_device`'s `VkPhysicalDeviceProperties2` query, stored `mesh_and_task_shader_derivatives` on `VulkanAdapterInfo`, and exposed `VulkanDevice::supports_mesh_and_task_shader_derivatives()`.
   - Live probing confirmed `mesh_derivs=false` on RTX 4060 Ti (matching `vulkaninfo`, where mesh shader derivatives silently return `0.0`) and `mesh_derivs=true` on Mesa Lavapipe (`llvmpipe LLVM 21.1.8`).

2. **Entry #444 Test 2 upgrade (`crates/al-rhi/tests/entry444_groupshared_atomic64_gather_dxil_dispatch_count_gpu_e2e.rs`)**:
   - Removed the obsolete `mapped_mask = 0xFFu` replacement workaround so `ms_6_5` and `lib_6_5` run the full `CheckAccessFullyMapped` residency checks alongside `cs_6_6` and `ps_6_6` on hardware GPUs (keeping non-sparse overloads on Lavapipe to avoid LLVM 21.1.8's known non-sparse `OpImageSparseGather` crash).

3. **Live GPU E2E suite (`crates/al-rhi/tests/entry450_checkaccess_quad_derivs_dxil_eval_gpu_e2e.rs`)**:
   - `entry450_checkaccess_fully_mapped_sparse_2x2_stages_gpu_e2e`: Builds real partially-mapped 2x2-tile sparse 2D `RGBA8_UNORM` and `R32_FLOAT` textures (`tile=128x128`, diagonal tiles `(0,0)` and `(1,1)` mapped, `(1,0)` and `(0,1)` unmapped). Verifies exact `0b1001` `CheckAccessFullyMapped` masks and mapped tile values for `GatherRed`, `GatherGreen`, and `GatherCmpRed` across `cs_6_6`, `ps_6_6`, `ms_6_5`, and DXR `lib_6_5`, gated cleanly on `sparse_img2d`, `shader_residency`, `mesh`, and `rt_pipe`.
   - `entry450_sm66_quad_and_derivs_ps66_cs66_ms65_gpu_e2e`: Verifies all 7 SM 6.6 quad intrinsics (`QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`, `QuadReadLaneAt`, `QuadSwapX`, `QuadSwapY`, `QuadSwapDiagonal`) across `ps_6_6`, `cs_6_6`, and `ms_6_5`, and all 7 derivative intrinsics (`ddx`, `ddy`, `ddx_coarse`, `ddy_coarse`, `ddx_fine`, `ddy_fine`, `fwidth`) plus nonlinear checker `ddx_fine` across `ps_6_6`, `cs_6_6`, and `ms_6_5` (with `ms_6_5` derivatives gated cleanly on `supports_mesh_and_task_shader_derivatives()`, handling both 2D `DerivativeGroupQuadsKHR` quads and linear 1D subgroup quads accurately).
   - `entry450_binary_dxil_quad_checkaccess_mspos_eval_gpu_e2e`: Executes binary DXIL `cs_6_6` (`dx.op.quadOp` directions `0..=2`, `dx.op.quadReadLaneAt`, sparse `dx.op.textureGather` + `dx.op.checkAccessFullyMapped` across mapped and unmapped tiles on a real 2x2 sparse 2D texture) and binary DXIL `ps_6_6` (`dx.op.texture2DMSGetSamplePosition` verifying all 4 standard 4x MSAA positions dynamically, plus multi-row `evalCentroid`/`evalSampleIndex`/`evalSnapped` targeting `Location 2` with a trap `10.0` at `Location 1`). Allows spec-compliant `InterpolateAtCentroid` variation within `0.15` of pixel center (`0.5` on RTX 4060 Ti; `0.375` sample 0 on `llvmpipe` under sample-rate shading).
   - `entry450_combined_indirect_msaa_resolve_copy_timestamp_gpu_e2e`: Runs `DispatchIndirectCounted` (GPU-written count `2`, padded 32-byte stride, non-zero offset), `DrawIndexedIndirect` (GPU-written count `2` clamping out a magenta trap quad `iid = 2`, reading the compute output buffer), 4x MSAA `ResolveSubresource` (averaging per-sample red/blue into purple `[127, 0, 127, 255]` / `[128, 0, 128, 255]`), `CopyTextureToBuffer`, and a 64-bit timestamp `QueryHeap` (4 timestamps resolved into a `0xA5` sentinel-guarded buffer at offset `32`) in one multi-pass batch.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `sparse2d=true`, `residency=true`, `mesh=true`, `rt_pipe=true`, `subg_quad=true`, `cs_deriv_quads=true`, `mesh_derivs=false`):
  - `entry450_`: **4 passed, 0 failed, 0 ignored** (`0.76s`; `sparse_checkaccess` `tile=128x128 cs=ok ps=ok ms=true lib=true`; `quad_derivs` `ps=ok cs=true ms_quad=true ms_deriv=false`; `dxil_quad_eval` `cs_quad_sparse=ok ps_mspos_multirow_eval=ok`; `combined_stress` `stats=[3, 4] left=[127, 0, 127, 255] tr=[0, 255, 0, 255] br=[0, 0, 0, 255] elapsed=0.019072ms`)
  - `entry447_`: **4 passed, 0 failed, 0 ignored** (`2.07s`)
  - `entry444_`: **4 passed, 0 failed, 0 ignored** (`1.16s`; upgraded `ms_6_5` and `lib_6_5` `CheckAccessFullyMapped`)
  - `entry441_`: **4 passed, 0 failed, 0 ignored** (`0.75s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `sparse2d=true`, `residency=true`, `mesh=true`, `rt_pipe=true`, `subg_quad=true`, `cs_deriv_quads=true`, `mesh_derivs=true`):
  - `entry450_`: **4 passed, 0 failed, 0 ignored** (`0.23s`; `sparse_checkaccess` `tile=128x128 cs=ok ps=ok ms=true lib=true`; `quad_derivs` `ps=ok cs=true ms_quad=true ms_deriv=true`; `dxil_quad_eval` `cs_quad_sparse=ok ps_mspos_multirow_eval=ok`; `combined_stress` `stats=[3, 4] left=[128, 0, 128, 255] tr=[0, 255, 0, 255] br=[0, 0, 0, 255] elapsed=18.820686ms`)
  - `entry447_`: **4 passed, 0 failed, 0 ignored** (`0.34s`)
  - `entry444_`: **4 passed, 0 failed, 0 ignored** (`0.63s`)
  - `entry441_`: **4 passed, 0 failed, 0 ignored** (`0.42s`)
