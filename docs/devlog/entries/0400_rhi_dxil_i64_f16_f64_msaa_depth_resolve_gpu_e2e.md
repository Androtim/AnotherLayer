# Entry #400: Live RTX 4060 Ti + WSL Lavapipe GPU E2E for Un-Primed DXIL i64/f16/f64, MSAA 4x Color/Depth Resolve, and Sub-Box Texture Copies

- Date: 2026-12-20
- Branch: `entry400-rhi-dxil-f16-f64-i64-msaa-depth-resolve-gpu-e2e` (base `4eaa02f`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0400_rhi_dxil_i64_f16_f64_msaa_depth_resolve_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Verified Entry #396 un-primed precompiled DXIL `i64`, `f16` (`half`), and `f64` (`double`) shaders live on both **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `sg_size=32`) and **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `sg_size=8`), removed the temporary `_prime_i64` workaround in Entry #393, enabled Vulkan `shaderFloat64` when advertised by the adapter, and verified real-world MSAA 4x color/depth resolve (`ResolveSubresource` + `ResolveSubresourceRegion` Min/Max/SampleZero + `Texture2DMS.Load(xy, s)`) and multi-mip 2D, 2D array slice, and 3D volume sub-box `CopyTextureToTextureRegion` copies with non-zero source and destination offsets.

## Fixes & Changes Made

1. **Enabled Vulkan `shaderFloat64` in [vulkan.rs](../../../crates/al-rhi/src/vulkan.rs)**:
   - Added core `VkPhysicalDeviceFeatures` index `39` (`shaderFloat64`) to `CORE_D3D12_FEATURE_INDICES` so adapters advertising 64-bit float support enable it during `vkCreateDevice` (required for `OpCapability Float64` / DXIL `double`).
   - Added `shader_float64_enabled` tracking and `VulkanDevice::supports_shader_float64(&self) -> bool`, matching `supports_shader_float16` and `supports_shader_int64`.
2. **Removed Entry #393 `_prime_i64` workaround in [entry393_int64_arith_and_dxil_sm66_sm67_gpu_e2e.rs](../../../crates/al-rhi/tests/entry393_int64_arith_and_dxil_sm66_sm67_gpu_e2e.rs)**:
   - Deleted the leading `waveMultiPrefixOp.i64` priming call before `val32_z64` (`zext`) / `val64` (`add`). All 5 Entry #393 tests now execute un-primed and pass live on both RTX 4060 Ti and WSL Lavapipe.
3. **Audited `d3d12_vk_exec` MSAA resolve and sub-box texture copy paths (`submit.rs`, `ffi.rs`, `memory.rs`)**:
   - No additional bugs were found in `record_resolve_subresource_with_mode`, `d3d12_resolve_mode_to_vk`, `record_copy_image_region`, or `CopyBufferToTexture` / `CopyTextureToBuffer`.
4. **Added live GPU E2E suite [entry400_dxil_i64_f16_f64_msaa_depth_resolve_gpu_e2e.rs](../../../crates/al-rhi/tests/entry400_dxil_i64_f16_f64_msaa_depth_resolve_gpu_e2e.rs)** (5 tests):
   - `entry400_dxil_unprimed_i64_arith_div_cmp_select_gpu_e2e`: Precompiled un-primed DXIL `cs_6_6` verifying `zext`, `add`, `mul`, `udiv`, `urem`, `icmp ugt`, `select`, `lshr`, and `trunc` across 8 lanes with strict capability gating (`Int64` only).
   - `entry400_dxil_unprimed_f16_half_gpu_e2e`: Precompiled un-primed DXIL `cs_6_6` verifying `fptrunc`, `fadd`, `fmul`, `fcmp ogt`, `select`, `fpext`, binary16 rounding (`1.0 + 2^-12` rounds to `1.0`), and exact binary16 ULP (`1.0 + 2^-10`) across 8 lanes (`Float16` only).
   - `entry400_dxil_unprimed_f64_double_gpu_e2e`: Precompiled un-primed DXIL `cs_6_6` verifying `sitofp`, `fadd`, `fsub`, `fmul`, `fcmp ogt`, `select`, and `fptosi` across 8 lanes, proving genuine >24-bit mantissa precision (`1.0 + (tid + 1) * 1e-12` and `2^24 + 3 + tid`) live on GPU (`Float64` only).
   - `entry400_msaa4x_color_depth_resolve_and_per_sample_readback_gpu_e2e`: 16x16 MSAA 4x color (`R8G8B8A8_UNORM`) + depth (`D32_FLOAT`) pass combining a partial-coverage diagonal triangle on the left half (`partial_pixels=16`) with distinct `SV_SampleIndex` colors and `SV_Depth` (`0.2, 0.4, 0.6, 0.8`) on the right half; verifies exact per-sample `Texture2DMS<float4, 4>.Load(xy, s)` readback via compute, hardware `ResolveSubresource` average color resolve, and `ResolveSubresourceRegion` depth resolve (`Min`, `Max`, `SampleZero` where advertised).
   - `entry400_subbox_copy_texture_region_mip_array_3d_gpu_e2e`: Verifies non-zero `(src_x, src_y, src_z)` -> `(dst_x, dst_y, dst_z)` `CopyTextureToTextureRegion` across multi-mip 2D (mip 1, 3x3 box), 2D texture array (slice 2 -> slice 1, 4x3 box), and 3D volume texture (mip 0 3x2x3 box and mip 1 2x2x2 box), asserting every copied texel/voxel and every untouched border, mip, and slice matches sentinel bytes.

## Verification

- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `sg_size=32`, `f16=true`, `f64=true`, `i64=true`, `srs=true`, `ds_resolve=0x2f`):
  - `entry393_` (workaround removed): **5 passed, 0 failed, 0 skipped** (0.76s)
  - `entry400_`: **5 passed, 0 failed, 0 skipped** (0.70s; `partial_pixels=16`, `has_min=true`, `has_max=true`, `has_s0=true`)
  - `entry397_` regression: **3 passed, 0 failed, 0 skipped** (0.43s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `sg_size=8`, `f16=true`, `f64=true`, `i64=true`, `srs=true`, `ds_resolve=0x1`, `CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`):
  - `entry393_` (workaround removed): **5 passed, 0 failed, 0 skipped** (0.34s)
  - `entry400_`: **5 passed, 0 failed, 0 skipped** (0.24s; `partial_pixels=16`, `has_min=false`, `has_max=false`, `has_s0=true`; Lavapipe advertises only `SAMPLE_ZERO`)
  - `entry397_` regression: **3 passed, 0 failed, 0 skipped** (0.10s; skips only `VK_EXT_conservative_rasterization`)
- Formatting, lint, and policy checks:
  - `cargo fmt --check`: passed
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed (0 errors, 0 clippy warnings)
  - Zero em dashes and zero banned words in changed/added files.
