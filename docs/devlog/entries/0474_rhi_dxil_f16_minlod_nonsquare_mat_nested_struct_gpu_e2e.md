# Entry #474: Live RTX 4060 Ti + WSL Lavapipe E2E for DXIL `f16`/`i16` + `MinLod`, Non-Square Matrix & Nested Structs, Cross-Queue Handoff, and Predicated `CopyBufferRegion`

- Date: 2026-12-21
- Branch: `entry474-rhi-dxil-f16-minlod-nonsquare-mat-nested-struct-gpu-e2e` (base `bba155e`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0474_rhi_dxil_f16_minlod_nonsquare_mat_nested_struct_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched)

## Summary

Added the 4-test live GPU E2E suite in [entry474_dxil_f16_minlod_nonsquare_mat_nested_struct_gpu_e2e.rs](../../../crates/al-rhi/tests/entry474_dxil_f16_minlod_nonsquare_mat_nested_struct_gpu_e2e.rs) and fixed the missing `SetPredication` gate on `CopyBufferRegion` in `crates/al-rhi/src`.

### `crates/al-rhi/src` Fix

- **Predicated `CopyBufferRegion` via compute dispatch** (`d3d12_vk_exec/indirect.rs`, `d3d12_vk_exec/submit.rs`, `d3d12_vk_exec/mod.rs`, `d3d12_vk_exec/memory.rs`):
  - Per the Vulkan spec, `vkCmdCopyBuffer` is excluded from `VK_EXT_conditional_rendering` and runs unconditionally even inside `vkCmdBeginConditionalRenderingEXT` / `vkCmdEndConditionalRenderingEXT`.
  - Audited `crates/al-rhi/src/d3d12_vk_exec/submit.rs`: `DrawInstanced`, `DrawIndexedInstanced`, `DrawIndirect`, `DrawIndexedIndirect`, `DispatchMesh`, `DispatchMeshIndirect`, `Dispatch`, `DispatchIndirect`, and `DispatchIndirectCounted` already used conditional rendering, while `CopyBufferRegion` ignored `cur_predication`.
  - Added cached compute pipeline `PredicatedCopyBufferPipe` and `build_predicated_copy_buffer_spirv()` / `record_predicated_copy_buffer()` in `indirect.rs`, storing it on `D3d12VkExecutor` and destroying it in `Drop` (`mod.rs`). Uses a fast 32-bit word path when aligned and a race-free per-output-word byte-preserving path for arbitrary unaligned offsets/lengths, chunked for large copies.
  - Added `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` to `alloc_transient_bounce_buffer` (`memory.rs`) so predicated overlapping same-buffer copies (`BufferCopyPlan::OverlapBounce`) can bounce unconditionally to transient storage and run the predicated copy `bounce -> dst`.
  - Routed predicated `CopyBufferRegion` calls on Direct/Compute queues through `record_predicated_copy_buffer` with `CONDITIONAL_RENDERING_BIT_EXT` / `CONDITIONAL_RENDERING_READ_BIT_EXT` hazard tracking on `pred_buf_id` and compute cache invalidation.
  - Also fixed `OpUGreaterThan` (172) to `OpUGreaterThanEqual` (174) in `build_predicated_copy_buffer_spirv()` after the aligned `CopyBufferRegion` test caught a 1-word over-copy. (Noted the same pre-existing opcode `172` with `// OpUGreaterThanEqual` comment in `build_dispatch_count_preclamp_spirv()` as an out-of-scope follow-up.)

### 4-Test Live GPU E2E Suite

1. **`entry474_dxil_f16_i16_math_and_tex1d_3d_minlod_gpu_e2e`**:
   - Built binary DXIL SM 6.6 compute and pixel containers exercising `f16` math (`cos`, `deriv.fine.x`, `log2`, `saturate`, `fmax`, `fmad`, `dot2`) and `i16` math (`imax`, `umax`, `imad`) with 16-bit `rawBufferLoad` / `rawBufferStore`, verifying `OpFConvert`, `OpUConvert`, `OpSConvert` and exact GPU readback on both adapters.
   - Built binary DXIL SM 6.6 compute and pixel containers sampling multi-mip `Texture1D`, `Texture1DArray`, and `Texture3D` with `Sample`, `SampleBias`, `SampleLevel`, `SampleGrad`, and `CalculateLevelOfDetail`, proving compute `MinLod` clamping (`Sample(min_lod=1.0)` -> mip 1; `SampleBias(bias=0.5, min_lod=2.0)` -> mip 2) and pixel `CalculateLevelOfDetail` clamped output (`0.0..=2.01`) on both adapters.
2. **`entry474_nonsquare_matrix_and_nested_struct_ctor_all_5_stages_gpu_e2e`**:
   - Ran Entry #471's HLSL non-square matrix casts (`float3x4` <-> `float4x3`, `(float3x4)gM44`, `(float4x3)gM44`, scalar broadcast, zero cast, `transpose`, `mul`, `determinant`) and nested struct / array-of-struct constructors (brace-elided, braced, compound cast, zero cast, flat partial, expression init) using default column-major cbuffer packing across all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`) and verified exact CPU/GPU parity on both adapters.
3. **`entry474_cross_queue_timeline_handoff_2d_3d_array_gpu_e2e`**:
   - Chained `Copy -> Compute -> Direct Graphics -> Copy` strictly via timeline fence values `1 -> 2 -> 3 -> 4` with zero intermediate CPU waits across a buffer, 2D texture (`8x8`), 4-slice `Texture2DArray` (`4x4x4`), and `Texture3D` (`4x4x4`), verifying every buffer word, 2D texel, array slice, and 3D slice on both adapters.
4. **`entry474_set_predication_all_cmds_single_batch_gpu_e2e`**:
   - Wrote the predicate buffer on the GPU inside the same batch and verified all 4 `SetPredication` combinations (`EQUAL_ZERO` / `NOT_EQUAL_ZERO` on zero and non-zero offsets) across `DrawInstanced`, `DrawIndexedInstanced`, `DrawIndexedIndirect`, `Dispatch`, `DispatchIndirect`, `DispatchMesh`, and `CopyBufferRegion` (aligned, unaligned byte range, and overlapping same-buffer bounce) in a single `execute_batch` call on both adapters.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu cargo (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `f16=true`, `i16=true`, `sb16=true`, `mesh=true`, `task=true`, `rt=true`, `cond=true`):
  - `entry474_`: **4 passed, 0 failed, 0 ignored** (`0.84s`)
  - `entry472_`: **4 passed, 0 failed, 0 ignored** (`0.75s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `f16=true`, `i16=true`, `sb16=true`, `mesh=true`, `task=true`, `rt=true`, `cond=true`):
  - `entry474_`: **4 passed, 0 failed, 0 ignored** (`0.69s`)
  - `entry472_`: **4 passed, 0 failed, 0 ignored** (`0.38s`)
- Policy token and em/en dash scan across all touched files: 0 hits.
