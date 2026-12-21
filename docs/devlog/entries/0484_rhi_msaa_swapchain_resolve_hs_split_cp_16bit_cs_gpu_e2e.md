# Entry 0484: Direct MSAA Swapchain Resolve Fix (sRGB/UNORM/Typeless) & Live RTX 4060 Ti + Lavapipe E2E (HS5 Split CP, Non-DX12U 16-Bit Strides, 128-Cycle Eviction & Pipeline Cache)

Date: 2026-12-21
Branch: `entry484-rhi-msaa-swapchain-resolve-hs-split-cp-16bit-cs-gpu-e2e` (base `4faa592`)
Scope: `crates/al-rhi/**` and `docs/devlog/entries/0484_rhi_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` untouched).

## Summary

1. **Root Cause & Fix for Direct MSAA Resolve into Swapchain Backbuffers (Entry #479 `srgb-msaa-sapp_d3d11.exe` gap):**
   - Inspected `sokol_app.h` (`_sapp_d3d11_msaatex_color_format` and `_sapp_d3d11_create_default_render_target`) and `sokol_gfx.h` alongside `crates/al-rhi/src/d3d12_vk_exec/submit.rs` and `crates/al-rhi/src/wsi_presenter.rs`.
   - In Sokol's flip-model MSAA path, the 4x MSAA render target is created as `DXGI_FORMAT_B8G8R8A8_TYPELESS` (`90` -> `VK_FORMAT_B8G8R8A8_UNORM = 44`, `is_mutable = true`), while the swapchain backbuffer is promoted to `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` (`91` -> `VK_FORMAT_B8G8R8A8_SRGB = 50`).
   - `record_resolve_subresource_with_mode` in `crates/al-rhi/src/d3d12_vk_exec/submit.rs` previously returned early whenever `src_meta.6 != dst_meta.6` (`44 != 50`). Because it skipped both the resolve and the layout transition, the backbuffer stayed in `VK_IMAGE_LAYOUT_UNDEFINED`, causing `wsi_presenter.rs::record_present_commands` to treat `valid_src` as `None`, report `blits=0`, and emit its fallback clear `[0.04, 0.06, 0.11, 1.0]` (which encodes to `(56, 69, 93)` in `VK_FORMAT_50`).
   - **`crates/al-rhi/src/d3d12_vk_exec/memory.rs`**: Added `get_or_create_color_view_with_format_for_id` wrapping the existing `get_or_create_aspect_layered_view_with_dev` cache with an optional `vk_format_override`.
   - **`crates/al-rhi/src/d3d12_vk_exec/submit.rs`**: Imported `VK_RESOLVE_MODE_AVERAGE_BIT` and updated `record_resolve_subresource_with_mode` so paired linear/sRGB color formats (`R8G8B8A8` `37`/`43` and `B8G8R8A8` `44`/`50`) where at least one side is mutable resolve through matching dynamic-rendering color views (`vkCmdBeginRendering` + `VK_RESOLVE_MODE_AVERAGE_BIT`, preferring the sRGB format when both sides are mutable), transition `src` and `dst` to `VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL`, update `pending_write_stage2`/`pending_write_access2`, and set `*wrote_gpu_work = true` so `wsi_presenter.rs` always blits and captures the resolved image.

2. **New 4-Test Live GPU E2E Suite (`crates/al-rhi/tests/entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e.rs`):**
   - `entry484_msaa_resolve_into_srgb_and_unorm_present_gpu_e2e`: Renders a 4x MSAA triangle outputting linear `(0.5, 0.25, 0.25, 1.0)` and resolves directly into swapchain backbuffers across three cases: `B8G8R8A8_UNORM_SRGB` -> `B8G8R8A8_UNORM_SRGB` (`prefer_srgb = true`), `B8G8R8A8_UNORM_SRGB` -> `B8G8R8A8_UNORM` (`prefer_srgb = false`), and `B8G8R8A8_TYPELESS` -> `B8G8R8A8_UNORM_SRGB` (`prefer_srgb = true`). Verifies exact linear-to-sRGB values, non-fallback colors, `blit_count >= 1`, and captured RGBA8 parity.
   - `entry484_hs_split_cp_output_live_gpu_e2e`: Compiles and executes Entry #481's fixed SM5 `hs_5_0` split control-point outputs (`o0.xyz` + `o0.w`, both `Output` and `OutputControlPoint` variants, 2-D `dcl_input v[4][0].xyz`, dynamic `v[r0.x + 0][0]`) paired with `ds_5_0` `vicp[4][0].xy` live on GPU with `gs_spirv: None` and `dsv_format: 0`. Verifies 256/256 exact tessellated pixels (`(128, 64, 191, 255)`) propagating split `o0.w` values from `vicp[2].w` and `vicp[1].w`.
   - `entry484_non_dx12u_cs_ps_16bit_std430_stride_gpu_e2e`: Compiles Entry #481's non-DX12U HLSL `cs_6_6` and `ps_6_6` shaders with `StructuredBuffer<float16_t4>` and `RWStructuredBuffer<uint16_t2>`, asserts exact DXBC strides (`srv=8`, `uav=4`, `check=16`), and executes both stages live on GPU verifying tightly-packed 8-byte SRV addressing (8/8 elements) and 4-byte UAV addressing (8/8 non-overlapping elements via `gOut[i * 2]`).
   - `entry484_pipeline_cache_and_streaming_eviction_128cycle_gpu_e2e`: Runs 128 rapid upload/dispatch/readback/evict/re-resident/destroy cycles, checks `evict_resources` frees memory every cycle (`98304` bytes total), verifies `VkPipelineCache` flush + export + merge into a fresh `D3d12VkExecutor`, and verifies identical deterministic FNV-1a output hash (`0x57078f9a014f489b`) across all 128 cycles, reload, and both GPU backends.

## Follow-Up Gaps Found (Outside Entry #484 Scope)

- **`crates/al-shader/src/hlsl/lower.rs` 16-bit structured load/store lane packing:** While Entry #481 fixed the DXBC `DclResourceStructured` / `DclUavStructured` byte strides (`8` for `float16_t4`, `4` for `uint16_t2`), `lower.rs` still emits raw 32-bit `OP_LD_STRUCTURED` / `OP_STORE_STRUCTURED` words without unpacking/packing 16-bit lanes (`f16tof32`/`f32tof16`/bitfield ops). For example, `gIn[0]` holding `f16(1.0, -0.0)` returned raw packed word `0x80003C00` instead of unpacked `f32(1.0)` and `f32(-0.0)`, and adjacent threads writing `gOut[i]` wrote 8 bytes per thread into stride-4 slots. Left untouched because `crates/al-shader` is outside Entry #484 scope.
- **`crates/al-hle` sRGB RTV format propagation for typeless MSAA targets:** `D3d12ExecRenderTarget` does not yet carry an optional `rtv_dxgi_format`, so when an app creates an MSAA texture as `B8G8R8A8_TYPELESS` (`90`) and binds a `B8G8R8A8_UNORM_SRGB` (`91`) RTV, the draw pass still writes raw `UNORM` (`(127, 64, 64)`) instead of hardware linear-to-sRGB (`(188, 137, 137)`). Entry #484 resolves and presents the typeless target cleanly (`blits=1`, no fallback clear); forwarding `rtv_dxgi_format` is a small `al-hle` + `al-rhi` follow-up.

## Verification Matrix

| Check | Target / Toolchain | Result |
| --- | --- | --- |
| `cargo fmt -p al-rhi -- --check` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS |
| `cargo clippy -p al-rhi --tests -- -D warnings` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (0 warnings, 0 errors) |
| `cargo clippy -p al-rhi --tests -j 2 -- -D warnings` | WSL (`rustc 1.100.1`) | PASS (0 warnings, 0 errors) |
| `entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 1.13s) |
| `entry482_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 0.74s) |
| `entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`) | PASS (4/4 in 0.43s) |
| `entry482_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`) | PASS (4/4 in 0.20s) |

## Detailed Live Adapter Outputs

- **NVIDIA GeForce RTX 4060 Ti:**
  - `srgb_msaa_to_srgb_sc`: `bb=(188,137,137,255) cap=(188,137,137,255) blits=1`
  - `srgb_msaa_to_unorm_sc`: `bb=(188,137,137,255) cap=(188,137,137,255) blits=1`
  - `typeless_msaa_to_srgb_sc`: `bb=(127,64,64,255) cap=(127,64,64,255) blits=1`
  - `hs_output_split`: `lit=256 exact=256`, `hs_outcp_split`: `lit=256 exact=256`
  - `hlsl_16bit_stride`: `cs_hits=8/8 ps_hits=8/8 dxbc_strides=(srv=8,uav=4)`
  - `pipe_cache_evict`: `cycles=128 freed_bytes=98304 cache_bytes=7081 hash=0x57078f9a014f489b`
- **WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`):**
  - `srgb_msaa_to_srgb_sc`: `bb=(187,137,137,255) cap=(187,137,137,255) blits=1`
  - `srgb_msaa_to_unorm_sc`: `bb=(187,137,137,255) cap=(187,137,137,255) blits=1`
  - `typeless_msaa_to_srgb_sc`: `bb=(128,64,64,255) cap=(128,64,64,255) blits=1`
  - `hs_output_split`: `lit=256 exact=256`, `hs_outcp_split`: `lit=256 exact=256`
  - `hlsl_16bit_stride`: `cs_hits=8/8 ps_hits=8/8 dxbc_strides=(srv=8,uav=4)`
  - `pipe_cache_evict`: `cycles=128 freed_bytes=98304 cache_bytes=32 hash=0x57078f9a014f489b`

## Scope & Files Changed

- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/submit.rs`
- `crates/al-rhi/tests/entry484_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e.rs` (new)
- `docs/devlog/entries/0484_rhi_msaa_swapchain_resolve_hs_split_cp_16bit_cs_gpu_e2e.md` (new)
