# Entry 0480: RHI Tessellation Audit + Live RTX 4060 Ti & Lavapipe E2E (VRS Tier 1/2, Depth Clip/Clamp/Bias/Sub-Range, 32-Step Async Queue Overlap, Texture Sub-Box & BC Copy)

Date: 2026-12-21
Branch: `entry480-rhi-vrs-depth-clamp-async-overlap-texcopy-gpu-e2e` (base `ed51618`)

## Summary

1. **RHI Tessellation Pipeline Creation Audit (Entry #477 `d3d11_iso_tess.exe` finding):**
   - Audited `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs` (`compile_graphics_pipeline_raw`, `build_graphics_pipeline_stages`, `resolve_tessellation_patch_control_points`), `ffi.rs`, and `submit.rs` for `VS + HS + DS + PS` pipelines with no geometry shader (`gs_spirv: None`) and no depth attachment (`depth_format = 0`).
   - Confirmed `al-rhi` sets `VK_PRIMITIVE_TOPOLOGY_PATCH_LIST`, populates `VkPipelineTessellationStateCreateInfo` with patch control points derived from `D3D_PRIMITIVE_TOPOLOGY_*_CONTROL_POINT_PATCHLIST` (`36 -> 4`), keeps `primitive_restart_enable = 0`, extracts per-stage entry point names using exact SPIR-V execution models (`0`, `1`, `2`, `4`), disables depth/stencil test and write when `depth_format == 0`, and leaves `domain_origin` at Vulkan's default upper-left origin matching D3D11/D3D12.
   - Re-verified `d3d11_iso_tess.exe` live under WSL Lavapipe (`NIR_DEBUG=validate`, `MESA_DEBUG=1`): still emits `vkCreateGraphicsPipelines failed (res=-13, pso=14, rts=[37], ds=0, cull=1, inputs=[("POSITION", 0, 0)], attrs=1, binds=1)` with `hle_errors=3` and `pso_compiled=0`, where `res=-13` is `VK_ERROR_UNKNOWN` inside driver shader compilation/linking.
   - Confirmed `crates/al-rhi` itself handles `VS + HS + DS + PS` without GS and with `ds=0` cleanly: `entry476_fxc_hs5_tessellation_live_gpu_e2e` passes on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe (`tri_u_solid=1458 wire_1=162 wire_6=712 wire_distinct=503 tri_join_solid=1458 quad_u_solid=2704`).
   - Root cause belongs to the shader/interface layer (outside Entry #480 scope): `d3d11_iso_tess`'s `hs_t.h` declares split control-point outputs (`dcl_output o0.xyz` for `POSITION0` and `dcl_output o0.w` for `TEXCOORD0`) while `ds_t.h` reads only `vicp[4][0].xy` with a vertex input attribute `POSITION`. Left `crates/al-shader` untouched for a dedicated follow-up worker.

2. **New 4-Test Live GPU E2E Suite (`crates/al-rhi/tests/entry480_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e.rs`):**
   - `entry480_vrs_tier1_and_tier2_shading_rate_gpu_e2e`: Renders a `128x128` (`16,384` px) fullscreen pass with a PS `RWStructuredBuffer<uint>` `InterlockedAdd` invocation counter.
     - **RTX 4060 Ti (`fsr=true max=[4,4] fsr_att=true r8u=true non_trivial=true texel=16x16`):** `1x1=16384`, `2x2=4096` (exact 1/4), `4x4=1024` (exact 1/16), Tier 2 `OVERRIDE` (left `1x1`, right `4x4` in `8x8` `R8_UINT` SRI) = `8704` (exact `8192 + 512`), Tier 2 `MAX` (base `2x2` combined with SRI `[1x1|4x4]`) = `2560` (exact `2048 + 512`), with all `16,384` pixels colored green in every pass.
     - **WSL Mesa Lavapipe (`fsr=false max=[1,1] fsr_att=false`):** Gracefully falls back (`1x1=16384`, `2x2=16384`, `4x4=16384`, `tier2=(unsupported)`) with zero errors and all `16,384` pixels colored green.
   - `entry480_depth_clip_clamp_bias_viewport_subrange_gpu_e2e`: Tests `DepthClipEnable = TRUE` (clips `z = 1.5` and `z = -0.5`) vs `DepthClipEnable = FALSE` (clamps `z = 1.5 -> 1.0` and `z = -0.5 -> 0.0`), dynamic `DepthBias` (constant `0.0` fails `LESS` vs `-10000.0` passes `LESS`), `SlopeScaledDepthBias` (`-4.0` passes `LESS` vs `+4.0` fails `LESS` on a sloped quad), and viewport sub-range (`min_depth = 0.25`, `max_depth = 0.75`) verifying exact depth readback (`0.25`, `0.50`, `0.75`, plus clamped `0.75` and `0.25`).
   - `entry480_async_copy_compute_direct_32step_overlap_gpu_e2e`: Chains 32 steps (`96` async submissions, `sync_wait = false`) across `Copy`, `Compute`, and `Direct` queues linked by three Vulkan timeline semaphores (`F_COPY`, `F_CMP`, `F_DIR`) with zero intermediate CPU waits. Both RTX 4060 Ti and WSL Mesa Lavapipe produced identical SHA-256 readback hashes matching the CPU reference (`buf_sha=35dcf86f`, `tex_sha=aee3d362`).
   - `entry480_tex3d_array_bc_block_depth_stencil_copy_gpu_e2e`: Verifies four `CopyTextureRegion` edge cases on both adapters:
     - `16x16x8` `Texture3D` sub-box copy (`src=[4,4,2] -> dst=[2,6,3]`, `extent=[6,5,3]`), checking every voxel inside and outside the sub-box.
     - `32x32` 4-layer, 3-mip `Texture2DArray` non-zero mip + non-zero slice sub-box copy (`mip=1 slice=2 -> mip=1 slice=1`) and cross-mip copy (`mip=1 slice=3 -> mip=2 slice=3`), verifying untouched sibling mips and slices.
     - `BC1_UNORM`, `BC3_UNORM`, and `BC7_UNORM` `16x16` textures with block-aligned `8x8` sub-rect uploads at `(4, 4)`, compute-shader `SampleLevel` decoding verification for all `256` texels, and raw block readback equality via `CopyTextureToBuffer`.
     - `D32_FLOAT_S8X24_UINT` and `D24_UNORM_S8_UINT` aspect-isolated `DEPTH_BIT` readback via `CopyTextureToBuffer`, partial `CopyTextureToTextureRegion` transfer of depth+stencil, and stencil `EQUAL` render-pass verification (`0x5A` left half green, `0x11` right half blue).

## Verification Matrix

| Check | Target / Toolchain | Result |
| --- | --- | --- |
| `cargo fmt -p al-rhi -- --check` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS |
| `cargo clippy -p al-rhi --tests -- -D warnings` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (0 errors, 0 clippy warnings) |
| `cargo clippy -p al-rhi --tests -j 2 -- -D warnings` | WSL (`rustc 1.100.1` / `cargo 1.100.1`) | PASS (0 errors, 0 clippy warnings) |
| `entry480_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 0.86s) |
| `entry476_fxc_hs5_tess_16bit_stride_predicated_dxr_srgb_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 1.18s) |
| `entry480_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8`) | PASS (4/4 in 0.43s) |
| `entry476_fxc_hs5_tess_16bit_stride_predicated_dxr_srgb_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8`) | PASS (4/4 in 0.47s) |

## Detailed Live Adapter Outputs

- **RTX 4060 Ti (`entry480_`):**
  - `vrs_t1_t2`: `fsr=true 1x1=16384 2x2=4096 4x4=1024 tier2=(texel=16x16 sri=8x8 override=8704 max=2560)`
  - `depth_clip_bias_vp`: `dclamp=true dclip=true` (all clip, clamp, constant bias, slope bias, and `[0.25, 0.75]` sub-range checks passed)
  - `async_32step`: `steps=32 submissions=96 buf_sha=35dcf86f tex_sha=aee3d362`
  - `texcopy_edge`: PASS (3D sub-box, Tex2DArray mip+slice+cross-mip, BC1/BC3/BC7 sub-rect + raw blocks, D32_S8 & D24_S8 depth/stencil)
- **WSL Mesa Lavapipe (`entry480_`):**
  - `vrs_t1_t2`: `fsr=false 1x1=16384 2x2=16384 4x4=16384 tier2=(unsupported)`
  - `depth_clip_bias_vp`: `dclamp=true dclip=true`
  - `async_32step`: `steps=32 submissions=96 buf_sha=35dcf86f tex_sha=aee3d362` (exact hash match with RTX 4060 Ti)
  - `texcopy_edge`: PASS

## Scope & Files Changed

- `crates/al-rhi/tests/entry480_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e.rs` (new)
- `docs/devlog/entries/0480_rhi_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e.md` (new)

`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` were left untouched. Zero external crates added.
