# Entry #544: Multi-Slot Instancing, Strip-Cut Primitive Restart, `D32_FLOAT` Depth Copy + Depth Clamp, and `ByteAddressBuffer`/Half/Bitcast Math GPU E2E

Date: 2026-12-21
Branch: `entry544-rhi-instancing-strip-cut-depth-copy-clamp-and-bab-gpu-e2e` (base `e0579f1`)

## Summary

Added a new live dual-adapter GPU E2E test suite (`crates/al-rhi/tests/entry544_instancing_stripcut_depthcopy_and_bab_gpu_e2e.rs`) covering multi-slot vertex buffer instancing with per-instance step-rate divisors, `TRIANGLESTRIP` primitive restart on both `R16_UINT` and `R32_UINT`, `D32_FLOAT` sub-region `CopyTextureToTextureRegion` followed by `SHADER_RESOURCE` reads across `cs_6_6` and `ps_6_6`, `depth_clip_enable = false` (`depth_clamp_enable = true`) vs clipping, and Entry #540's audited `ByteAddressBuffer` / `RWByteAddressBuffer` + bitcast/half/math intrinsics across `cs_6_6` and `ps_6_6`.

All 3 live GPU E2E tests passed on the first run on both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`) with zero resource or slab leaks on teardown. No production defects were exposed in `crates/al-rhi/`.

## What Was Verified

### Existing `crates/al-rhi/` Paths Audited
- **`resolve_primitive_restart_enable` & `D3d12ExecStripCutValue`** (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`): properly enables `primitiveRestartEnable` only on non-tessellated strip topologies when the bound index buffer width (`R16_UINT` = `57`, `R32_UINT` = `42`) matches `Cut0xFFFF` / `Cut0xFFFFFFFF`.
- **`build_vertex_input_descs_with_divisors`** (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`): properly emits `VK_VERTEX_INPUT_RATE_VERTEX` vs `VK_VERTEX_INPUT_RATE_INSTANCE` bindings and chains `VkPipelineVertexInputDivisorStateCreateInfoEXT` for `step_rate > 1` and `step_rate == 0` when supported.
- **`record_copy_image_region` & `image_barrier_aspect_mask`** (`crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `barriers.rs`): properly sets `VK_IMAGE_ASPECT_DEPTH_BIT` on `D32_FLOAT` depth copies and transitions destinations into `DEPTH_STENCIL_READ_ONLY_OPTIMAL` for `SHADER_RESOURCE` reads.
- **`depth_clamp_enable` & `VK_EXT_depth_clip_enable`** (`crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`, `vulkan.rs`): properly enables `depthClampEnable = VK_TRUE` and chains `depthClipEnable = VK_FALSE` when `spec.depth_clamp_enable` is `true` and supported by the device.

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry544_instancing_stripcut_depthcopy_and_bab_gpu_e2e.rs`)
- **`entry544_instanced_multislot_step_rate_and_strip_restart_gpu_e2e`**:
  - Slot 0 `PerVertex` unit quad + Slot 1 `PerInstance` transforms/colors with `instance_count = 8`, testing `step_rate = 1` (`DrawInstanced` with `SV_InstanceID` encoded in the blue channel and empty column gaps verified), `step_rate = 2` (`DrawIndexedInstanced`, confirming consecutive pairs share palette colors), and `step_rate = 0` (confirming all 8 instances share entry 0 and ignore decoy entry 1).
  - `TRIANGLESTRIP` primitive restart separating a green left quad and a blue right quad in a single draw for both `0xFFFF` (`R16_UINT`) and `0xFFFF_FFFF` (`R32_UINT`), checking every pixel across the entire separating gap (`x in [21, 43), y in [0, 32)`) is strictly `[0, 0, 0, 0]`.
- **`entry544_depth_texture_copy_srv_read_and_depth_clamp_gpu_e2e`**:
  - Renders `z = 0.25` and `z = 0.75` into a `32x32` `D32_FLOAT` target cleared to `1.0`, copies the top `32x24` sub-region via `CopyTextureToTextureRegion` into a second `D32_FLOAT` target pre-cleared to sentinel `0.125`, transitions to `SHADER_RESOURCE`, and verifies `[0.25, 0.75, 1.0, 0.125]` within `1e-4` using both `Load` and `SampleLevel` in `cs_6_6` and `Load` in `ps_6_6`.
  - Draws out-of-range quads at `z = -0.5` (red) and `z = 1.5` (blue) against a depth target cleared to `0.5`: verifies `depth_clamp_enable = false` clips both quads cleanly (color empty, depth remains `0.5`), `depth_clamp_enable = true` with `ALWAYS` preserves both quads and clamps depth to `0.0` and `1.0` respectively, and `depth_clamp_enable = true` with `LESS` lets `z = -0.5` (clamped `0.0 < 0.5`) pass while rejecting `z = 1.5` (clamped `1.0 < 0.5`).
- **`entry544_byteaddress_and_f16_bitcast_math_live_gpu_e2e`**:
  - Executes `ByteAddressBuffer` / `RWByteAddressBuffer` (`Load`/`Load2`/`Load3`/`Load4`/`Store`/`Store2`/`Store3`/`Store4`) alongside `asfloat`/`asint`/`asuint`/`f16tof32`/`f32tof16`/`mad`/`rcp`/`rsqrt` across both `cs_6_6` and `ps_6_6`.
  - Verifies 24/24 bit-exact `u32` words on both stages, `ps_6_6` `R32G32B32A32_FLOAT` RTV output `[1.0, -2.5, 0.25, 0.75]`, and zero leaks (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`, `recycled_slab_stats() == (0, 0)`).

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- Adapter caps: `discrete=true depth_clamp=true depth_clip_ext=true vb_divisor=true vb_zero_divisor=true`.
- `entry544_instancing_stripcut_depthcopy_and_bab_gpu_e2e`: **3 passed, 0 failed** (`1.01s`).
  - `bab_math`: 24/24 bit-exact words on `cs_6_6` and `ps_6_6`, `rt=[1.0, -2.5, 0.25, 0.75]`.
  - `depthcopy_clamp`: `cs_vals=[0.25, 0.75, 1.0, 0.125, 0.25, 0.75, 1.0, 0.125]`, `depth_clamp=true`.
  - `instancing_stripcut`: `sr1=8 inst`, `sr2=true`, `sr0=true`, `strip_u16=OK`, `strip_u32=OK`.
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-rhi -- --check`: passed (`WIN_FMT_CHECK=0`).
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`WIN_CLIPPY=0`, zero warnings).

### WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- Adapter caps: `discrete=false depth_clamp=true depth_clip_ext=true vb_divisor=true vb_zero_divisor=true`.
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`29.33s`, `HLE_OK`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`22.13s`, `CLIPPY_OK`, zero warnings).
- `entry544_instancing_stripcut_depthcopy_and_bab_gpu_e2e`: **3 passed, 0 failed** (`0.31s`, `E2E_OK`).
  - `bab_math`: 24/24 bit-exact words on `cs_6_6` and `ps_6_6`, `rt=[1.0, -2.5, 0.25, 0.75]`.
  - `depthcopy_clamp`: `cs_vals=[0.25, 0.75, 1.0, 0.125, 0.25, 0.75, 1.0, 0.125]`, `depth_clamp=true`.
  - `instancing_stripcut`: `sr1=8 inst`, `sr2=true`, `sr0=true`, `strip_u16=OK`, `strip_u32=OK`.

## Scope

Only `crates/al-rhi/tests/entry544_instancing_stripcut_depthcopy_and_bab_gpu_e2e.rs` and `docs/devlog/entries/0544_rhi_instancing_stripcut_depthcopy_and_bab_gpu_e2e.md` were added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
