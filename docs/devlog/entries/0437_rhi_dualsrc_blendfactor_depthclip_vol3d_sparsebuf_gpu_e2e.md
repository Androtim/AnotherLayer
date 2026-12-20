# Entry #437: Live GPU E2E for Dual-Source Blending, Dynamic BlendFactor, LogicOp, Alpha-to-Coverage, Depth Clamping, Winding/Wireframe, Texture3D Trilinear, CubeArray12, and Sparse Buffers

- Date: 2026-12-20
- Branch: `entry437-rhi-dualsrc-blendfactor-depthclip-vol3d-sparsebuf-gpu-e2e` (base `614a851`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0437_rhi_dualsrc_blendfactor_depthclip_vol3d_sparsebuf_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Added a 4-test live GPU E2E suite in [entry437_dualsrc_blendfactor_depthclip_vol3d_sparsebuf_gpu_e2e.rs](../../../crates/al-rhi/tests/entry437_dualsrc_blendfactor_depthclip_vol3d_sparsebuf_gpu_e2e.rs) verifying output-merger blend/logic/MSAA coverage, rasterizer depth clamping/winding/wireframe, 3D volume texture slice rendering with hardware trilinear filtering plus 12-face cubemap array rendering, and sparse reserved buffer 64 KiB tile mapping with live remapping across both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**. Also fixed two real `al-rhi` bugs found during the audit of `submit.rs` and `memory.rs`.

## Fixes in `crates/al-rhi`

1. **Per-slice `ClearRtv` on `Texture3D` (`crates/al-rhi/src/d3d12_vk_exec/submit.rs`)**:
   - Clearing a strict subset of Z slices on a 3D image (`is_3d && rects.is_empty() && (bl > 0 || lc < max_layers)`) previously called `emit_raw_clear_rtv(..., 0, 1, *color)`, which runs `vkCmdClearColorImage` and wipes all Z slices of the 3D volume.
   - Switched strict-subset 3D clears to a dynamic rendering pass (`VK_ATTACHMENT_LOAD_OP_CLEAR` / `VK_ATTACHMENT_STORE_OP_STORE`) on a 2D/2D-array slice view so sibling Z slices stay untouched. Verified live in Test 3 on both adapters.
2. **Sparse buffer memory type probing in `create_heap` (`crates/al-rhi/src/d3d12_vk_exec/memory.rs`)**:
   - `create_heap` previously probed `sparse_residency_image_2d` memory type bits for non-host-visible heaps but did not probe `sparse_residency_buffer` / `sparse_binding` buffers.
   - Added a sparse buffer probe (`VK_BUFFER_CREATE_SPARSE_BINDING_BIT` plus `VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT` when supported) and intersected its compatible memory type bits into `both` when non-empty.

## Test Coverage

1. `entry437_dualsrc_blendfactor_logicop_alpha2cov_msaa4x_gpu_e2e`:
   - Compiles HLSL `ps_5_1` dual-source pixel shader (`SV_Target0` + `SV_Target1`) and verifies `SRC1_COLOR` / `INV_SRC1_COLOR` and `SRC1_ALPHA` / `INV_SRC1_ALPHA` blending on both adapters (`dual_col=[89, 128, 89, 168]` / `[89, 127, 89, 169]`, `dual_alpha=[112, 133, 143, 168]` / `[113, 133, 142, 169]`).
   - Switches dynamic `OMSetBlendFactor` (`BLEND_FACTOR` / `INV_BLEND_FACTOR`) mid-batch on a single PSO across two quads (`bf_l=[102, 178, 166, 255]`, `bf_r=[214, 163, 184, 255]` / `[214, 163, 183, 255]`).
   - Verifies bitwise `LogicOp` modes `XOR`, `AND`, `OR`, and `COPY_INVERTED` match exact expected byte results (`[255, 102, 255, 0]`, `[0, 136, 0, 255]`, `[255, 238, 255, 255]`, `[170, 85, 240, 0]`) on both adapters.
   - Renders 5 strips at `alpha = 0.0 / 0.25 / 0.5 / 0.75 / 1.0` with `AlphaToCoverageEnable = true` on 4x MSAA and resolves via `ResolveSubresource`. Strip averages: RTX 4060 Ti `[0.0, 64.0, 127.0, 191.0, 255.0]`, Lavapipe `[0.0, 64.0, 128.0, 191.0, 255.0]`.
2. `entry437_depthclip_winding_cull_wireframe_gpu_e2e`:
   - Compares `DepthClipEnable = true` (clips `z = -0.5` and `z = +1.5`, preserves depth `0.5`) against `DepthClipEnable = false` (`depth_clamp_enable = true`, renders both quads and clamps depth to `0.0` and `1.0`, with `z = 0.25` written verbatim) via compute readback of `D32_FLOAT`.
   - Verifies `FrontCounterClockwise` (`false` vs `true`) paired with `CULL_MODE_BACK` and `CULL_MODE_FRONT` flips visible faces identically on both adapters: `cw_back=(false, true)`, `cw_front=(true, false)`, `ccw_back=(true, false)`, `ccw_front=(false, true)`.
   - Verifies wireframe fill mode (`FILL_MODE_WIREFRAME`) lights triangle edges (`wire_lit=204` on both adapters) while leaving the interior clear black (`[0, 0, 0, 255]`).
3. `entry437_vol3d_trilinear_and_cubearray12_gpu_e2e`:
   - Renders distinct XY gradients with non-linear Z bases (`[0.0, 0.25, 0.75, 1.0]`) into all 4 slices of a `Texture3D` (`R16G16B16A16_FLOAT`).
   - Issues `ClearRtv` targeting only slice 2 and confirms slice 2 clears to `[0.0, 0.0, 0.0, 1.0]` while slices 0, 1, and 3 remain intact (verifies the `submit.rs` fix live on both adapters).
   - Re-renders slice 2 and verifies hardware trilinear filtering across 8 coordinates (slice centers `z = 0.125, 0.375, 0.625, 0.875` plus fractional `(u, v, w)` including `z = 0.25, 0.4375, 0.5, 0.75`).
   - Renders 12 distinct colors into all 12 layers (2 cubes x 6 faces) of a `TextureCubeArray` (`R16G16B16A16_FLOAT`) and samples all 6 cardinal directions per cube accurately (12/12 on both adapters).
4. `entry437_sparse_reserved_buffer_tile_mapping_and_remap_gpu_e2e`:
   - Allocates a 256 KiB (4 x 64 KiB tiles) reserved sparse buffer with two device-local heaps (heap A: 128 KiB, heap B: 64 KiB).
   - Phase 1 maps tile 0 -> `(heap A, 0)` and tile 2 -> `(heap A, 1)` while leaving tiles 1 and 3 unmapped; compute readback confirms bit-exact data on tiles 0 and 2 and `0` on unmapped null tiles 1 and 3 on both adapters (`sparseResidencyBuffer = true` on both).
   - Phase 2 maps tile 1 -> `(heap B, 0)` and swaps tile 0 <-> tile 2 live via `update_tile_mappings` (unbinding before rebinding to avoid aliasing); compute readback confirms bit-exact swapped data across tiles 0, 1, and 2 while unmapped tile 3 still returns `0`.

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `dual_src=true`, `logic_op=true`, `depth_clamp=true`, `depth_clip_en=true`, `wire=true`, `sparse_bind=true`, `sparse_res_buf=true`, sparse buffer `align=65536`):
  - `entry437_`: **4 passed, 0 failed, 0 ignored** (0.56s)
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.79s)
  - `entry431_`: **4 passed, 0 failed, 0 ignored** (0.74s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `dual_src=true`, `logic_op=true`, `depth_clamp=true`, `depth_clip_en=true`, `wire=true`, `sparse_bind=true`, `sparse_res_buf=true`, sparse buffer `align=4096`):
  - `entry437_`: **4 passed, 0 failed, 0 ignored** (0.24s)
  - `entry434_`: **4 passed, 0 failed, 0 ignored** (0.32s)
  - `entry431_`: **4 passed, 0 failed, 0 ignored** (0.35s)
- Scope check: only `crates/al-rhi/src/d3d12_vk_exec/memory.rs`, `crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `crates/al-rhi/tests/entry437_dualsrc_blendfactor_depthclip_vol3d_sparsebuf_gpu_e2e.rs`, and `docs/devlog/entries/0437_rhi_dualsrc_blendfactor_depthclip_vol3d_sparsebuf_gpu_e2e.md` modified/added.
