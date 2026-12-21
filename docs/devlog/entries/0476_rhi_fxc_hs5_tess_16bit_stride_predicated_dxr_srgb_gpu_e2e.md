# Entry #476: RHI Pre-Clamp Opcode Fix, Spec-Compliant Predicated DXR, sRGB Swapchain Opt-In, and Live RTX 4060 Ti + WSL Lavapipe E2E

- Date: 2026-12-21
- Branch: `entry476-rhi-fxc-hs5-tess-16bit-stride-predicated-dxr-srgb-gpu-e2e` (base `feb7e26`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0476_rhi_fxc_hs5_tess_16bit_stride_predicated_dxr_srgb_gpu_e2e.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` untouched; zero external crates added)

## Summary

Closed the three RHI follow-up items surfaced by Entries #474 and #475, and verified all four new live GPU end-to-end tests on both the NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe (`llvmpipe`).

### `crates/al-rhi/src` Fixes

1. **`DispatchIndirectCounted` pre-clamp opcode fix** (`crates/al-rhi/src/d3d12_vk_exec/indirect.rs`):
   - Fixed `build_dispatch_count_preclamp_spirv()` where opcode `172` (`OpUGreaterThan`) was emitted instead of opcode `174` (`OpUGreaterThanEqual`), matching its comment and preventing thread `idx == max_count` from bypassing the bounds check.
2. **Spec-compliant predicated `TraceRays` and `DispatchRaysIndirect`** (`crates/al-rhi/src/d3d12_vk_exec/submit.rs`, `crates/al-rhi/src/d3d12_vk_exec/rt.rs`, `crates/al-rhi/src/d3d12_vk_exec/memory.rs`):
   - Live testing on the RTX 4060 Ti confirmed the Vulkan specification rule: `vkCmdTraceRaysKHR` is excluded from `VK_EXT_conditional_rendering` (same exclusion as `vkCmdCopyBuffer` in Entry #474), so wrapping `vkCmdTraceRaysKHR` directly still launched rays unconditionally when predicated off.
   - Added `alloc_transient_predicated_rt_args()` (512-byte buffer allocated with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`, `STORAGE_BUFFER`, `INDIRECT_BUFFER`, `TRANSFER_DST`, and `SHADER_DEVICE_ADDRESS`, retired with the batch fence) and `record_trace_rays_indirect_bda()`.
   - When `cur_predication` is active and both `VK_EXT_conditional_rendering` and `vkCmdTraceRaysIndirectKHR` are supported, `TraceRays` and `DispatchRaysIndirect` zero the transient indirect args `[0, 0, 0]`, copy the requested `[width, height, depth]` (from `vkCmdFillBuffer` staging for `TraceRays`, or from `arg_buf_id` for `DispatchRaysIndirect`) through `record_predicated_copy_buffer` inside `VK_EXT_conditional_rendering`, and launch through `vkCmdTraceRaysIndirectKHR`. Skipped predicates keep `[0, 0, 0]` and launch zero rays on both hardware and software adapters.
3. **Swapchain sRGB format selection opt-in and capture fix** (`crates/al-rhi/src/wsi_presenter.rs`, `crates/al-rhi/src/d3d12_vk_exec/mod.rs`):
   - Added `choose_surface_format_with_srgb(formats, prefer_srgb)` (keeping `choose_surface_format` UNORM-first for backward compatibility and existing tests; marked `#[cfg(test)]`). When `prefer_srgb` is true, it prefers `VK_FORMAT_B8G8R8A8_SRGB` (50) and `VK_FORMAT_R8G8B8A8_SRGB` (43).
   - Added `LiveVkSwapchain::create_with_srgb()` and `D3d12VkExecutor::create_swapchain_with_srgb()` while keeping `LiveSwapchainConfig` unchanged so `al-hle` stays untouched and compiles cleanly. Headless fallback creation, resize, present fallback, and `metrics()` all preserve `prefer_srgb` (`VK_FORMAT_R8G8B8A8_SRGB` vs `VK_FORMAT_R8G8B8A8_UNORM`).
   - Removed the redundant `powf(1.0 / 2.2)` pass inside `convert_captured_to_rgba8()` for `VK_FORMAT_*_SRGB` images, because Vulkan `vkCmdCopyImageToBuffer` returns bytes that hardware has already sRGB-encoded (re-applying gamma would double-encode captures).
   - Extended `swapchain_format_and_present_mode_negotiate_cleanly` to assert both `prefer_srgb = true` (50), `prefer_srgb = false` (44), and non-double-encoded BGRA-to-RGBA sRGB capture swizzling.

### 4-Test Live GPU E2E Suite

File: [entry476_fxc_hs5_tess_16bit_stride_predicated_dxr_srgb_gpu_e2e.rs](../../../crates/al-rhi/tests/entry476_fxc_hs5_tess_16bit_stride_predicated_dxr_srgb_gpu_e2e.rs)

1. **`entry476_fxc_hs5_tessellation_live_gpu_e2e`**:
   - Executed 6 unmodified Microsoft `fxc.exe` `hs_5_0` / `ds_5_0` DXBC binaries from Entry #473 (`FXC_HS_TRI_UNIFORM`, `FXC_HS_TRI_DISTINCT`, `FXC_HS_TRI_JOIN`, `FXC_HS_QUAD_UNIFORM`, `FXC_DS_TRI`, `FXC_DS_QUAD`).
   - Verified identical pixel coverage on RTX 4060 Ti and Lavapipe: `tri_u_solid=1458`, `wire_1=162`, `wire_6=712`, `wire_distinct=503`, `tri_join_solid=1458`, `quad_u_solid=2704`.
2. **`entry476_dx12u_16bit_std430_stride_gpu_e2e`**:
   - Verified Entry #473's exact `ArrayStride` decorations (`float16_t4` = 8, `int16_t2`/`uint16_t2` = 4) and exact readbacks across all 8 tightly packed elements on `ms_6_5`, `as_6_5`, and `lib_6_5` on both adapters.
   - Follow-up note (out of scope, `crates/al-shader` untouched): probing the non-DX12U `cs_6_6` path (`crates/al-shader/src/hlsl/lower.rs::byte_size_for`) still reports `ArrayStrides={4, 16}` because `lower.rs` sizes `Ty::Vec(_, n)` as `n * 4` rather than using `dx12u_spirv.rs`'s 16-bit `std430_size_align`.
3. **`entry476_predicated_dxr_and_counted_dispatch_boundary_gpu_e2e`**:
   - Verified `DispatchIndirectCounted` exact boundaries with `max_count = 2` and slot group counts `[1, 2, 4, 8]`: `0 -> 0`, `1 -> 1`, `2 -> 3`, `4 -> 3` (clamped at `max_count = 2`).
   - Verified D3D12 `SetPredication` (`EQUAL_ZERO` skips on `0`, `NOT_EQUAL_ZERO` skips on `1`) across both `TraceRays` and `DispatchRaysIndirect` on both adapters: `case[0]=0xDEADBEEF`, `case[1]=0x4760C0DE`, `case[2]=0x4760C0DE`, `case[3]=0xDEADBEEF`.
4. **`entry476_renderpass_copy_descriptors_srgb_roundtrip_gpu_e2e`**:
   - Verified explicit `cmd_translate` `BeginRenderPass` / `EndRenderPass` validation, dynamic rendering load/store ops (`DiscardResource` + `ClearRtv` + `DrawInstanced` preserving cleared pixels), heap-to-heap descriptor slot copying (`CopyDescriptorsSimple` model), hardware sRGB encoding across `R8G8B8A8_UNORM`, `R8G8B8A8_UNORM_SRGB`, `B8G8R8A8_UNORM`, and `B8G8R8A8_UNORM_SRGB`, and `LiveVkSwapchain::create_with_srgb(..., false/true)` headless format selection (`37` vs `43`/`50`).

## Follow-Up Notes (Outside Entry #476 Scope)

- **`crates/al-hle/src/d3d12_com.rs`**: Wire DXGI `UNORM_SRGB` swapchain requests into `D3d12VkExecutor::create_swapchain_with_srgb(..., true)` so Sokol `srgb-sapp_d3d11.exe` selects `VK_FORMAT_B8G8R8A8_SRGB` (50) live on Wayland/Win32.
- **`crates/al-shader/src/hlsl/lower.rs`**: Align `byte_size_for` 16-bit vector sizing with `dx12u_spirv.rs::std430_size_align` so `cs_6_6` emits stride `8` for `float16_t4` instead of `16`.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: `cargo 1.100.1` (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`, `LIBGL_ALWAYS_SOFTWARE=1`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS on Windows (1.98.1) and WSL (1.100.1) (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `f16=true`, `i16=true`, `sb16=true`, `mesh=true`, `task=true`, `rt=true`, `cond=true`):
  - `entry476_`: **4 passed, 0 failed, 0 ignored** (`1.01s`)
  - `entry474_`: **4 passed, 0 failed, 0 ignored** (`1.63s`)
  - `wsi_presenter::tests::swapchain_format_and_present_mode_negotiate_cleanly`: **1 passed, 0 failed** (`0.00s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `f16=true`, `i16=true`, `sb16=true`, `mesh=true`, `task=true`, `rt=true`, `cond=true`):
  - `entry476_`: **4 passed, 0 failed, 0 ignored** (`1.75s`)
  - `entry474_`: **4 passed, 0 failed, 0 ignored** (`0.42s`)
  - `wsi_presenter::tests::swapchain_format_and_present_mode_negotiate_cleanly`: **1 passed, 0 failed** (`0.00s`)
- Policy token and em/en dash scan across all modified and new files: 0 hits.
