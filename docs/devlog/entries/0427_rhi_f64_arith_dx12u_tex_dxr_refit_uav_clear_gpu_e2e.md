# Entry #427: Live GPU E2E for f64 Arithmetic, DX12U Texture Variants, DXR BLAS/TLAS Refit, UAV Clears, and CopyBufferRegion Stress

- Date: 2026-12-20
- Branch: `entry427-rhi-f64-arith-dx12u-tex-dxr-refit-uav-clear-gpu-e2e` (base `ed5bd5d`)
- Scope: `crates/al-rhi/**` and `docs/devlog/entries/0427_rhi_f64_arith_dx12u_tex_dxr_refit_uav_clear_gpu_e2e.md` only (0 external crates; `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `Cargo.lock` untouched)

## Summary

Audited and hardened `al-rhi`'s DXR acceleration structure update path in `d3d12_vk_exec/rt.rs` to add real `ALLOW_UPDATE` / `PERFORM_UPDATE` BLAS refit and TLAS update support (`BuildRaytracingAsEx`, `query_rt_as_prebuild_info_geoms_with_flags`, `d3d12_rt_as_build_flags_to_vk`), and added a 4-test live GPU E2E suite in [entry427_f64_arith_dx12u_tex_dxr_refit_uav_clear_gpu_e2e.rs](../../../crates/al-rhi/tests/entry427_f64_arith_dx12u_tex_dxr_refit_uav_clear_gpu_e2e.rs) verified bit-exact on both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe**.

## Hardening & Fixes in `crates/al-rhi`

- **`d3d12_vk_exec/rt.rs`, `types.rs`, `submit.rs`, `mod.rs`**:
  - Added D3D12-matching acceleration structure build flag constants (`D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE`, `ALLOW_COMPACTION`, `PREFER_FAST_TRACE`, `PREFER_FAST_BUILD`, `MINIMIZE_MEMORY`, `PERFORM_UPDATE`) and `d3d12_rt_as_build_flags_to_vk()` (enforcing mutual exclusion between `PREFER_FAST_TRACE` and `PREFER_FAST_BUILD`).
  - Tracked `build_flags` on `GpuAccelStructRes` so `PERFORM_UPDATE` validates that the source acceleration structure exists and was created with `ALLOW_UPDATE`, then reuses the source's exact Vulkan build flags (`VUID-vkCmdBuildAccelerationStructuresKHR-mode-04628`) and reuses the destination handle for in-place updates instead of destroying it.
  - Added backwards-compatible `D3d12ExecCommand::BuildRaytracingAsEx` (leaving `D3d12ExecCommand::BuildRaytracingAs` intact for `al-hle` and existing callers) and `D3d12VkExecutor::query_rt_as_prebuild_info_geoms_with_flags`.
  - Added a pre-build memory barrier before `vkCmdBuildAccelerationStructuresKHR` when any input buffer (vertex, index, AABB, instance, or scratch) has pending GPU writes (enabling GPU-side `CopyBufferRegion` vertex updates immediately before an in-place BLAS refit), and added `VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR` to the post-build barrier destination access mask so reusing one scratch buffer across sequential BLAS refit and TLAS update stays hazard-free.

## Test Coverage

1. `entry427_f64_arith_compare_ternary_intrinsics_live_gpu_e2e`:
   - Pure unmodified HLSL across `cs_6_6`, `ps_6_6`, and `ms_6_5` testing both Entry #421 repros (`double(1.5) + double(-10.0) + double(3.0) == -5.5` and `uint64_t(double(16) + double(8) * 0.25) + 21 == 39`), `>24-bit` mantissa precision (`1.0 + 2^-52` addition), scalar and `double2`/`double3`/`double4` `+`, `-`, `*`, `/`, unary `-`, comparisons, ternary, and `fma`/`mad`/`min`/`max`/`abs`/`clamp`/`rcp`/`sqrt`/`floor`/`ceil`/`trunc`/`frac`. Bit-exact IEEE-754 readback verified on both adapters.
2. `entry427_dx12u_tex_variants_and_rwtex_atomics_live_gpu_e2e`:
   - Pure unmodified HLSL `as_6_5 -> ms_6_5` and DXR `lib_6_5` exercising `Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray` (`SampleLevel` and `SampleCmpLevelZero`), `Texture2DMS.Load`, and `RWTexture1D` / `RWTexture2DArray` / `RWTexture3D` reads/writes and chained `InterlockedAdd` / `InterlockedMax` / `InterlockedXor` atomics across all three stages. Bit-exact output verified on both adapters.
3. `entry427_dxr_blas_refit_and_tlas_transform_mask_update_live_gpu_e2e`:
   - Builds a 2-instance triangle scene with `ALLOW_UPDATE`, verifies initial hit positions (`z = 2.0`, `z = 3.0`) and `InstanceID` (`7`, `42`), updates vertex positions via GPU-side `CopyBufferRegion` (`z = 2.0 -> 4.5`), refits the BLAS in-place with `PERFORM_UPDATE`, updates the TLAS with a `+1.5` Z translation on instance `0` and mask `0x00` on instance `1`, verifies updated hit position (`z = 6.0`, `InstanceID = 7`) and masked-out miss (`hit = 0`, sentinel `0xFFFF`), and verifies `PERFORM_UPDATE` rejects a non-`ALLOW_UPDATE` acceleration structure.
4. `entry427_clear_uav_and_copy_buffer_region_offset_stress_live_gpu_e2e`:
   - Verifies `FillBuffer` (uniform and distinct 4-component patterns including sNaN-shaped bits `0x7F80_0001`, negative/fractional values, and `-0.0`) and `ClearTextureRegion` (full and sub-box clears) across `RWBuffer`, `RWTexture2D`, `RWTexture2DArray`, and `RWTexture3D`, plus a 3-hop non-zero-offset `CopyBufferRegion` chain with guard-byte checks and overlapping forward/backward same-buffer `CopyBufferRegion` transfers.

## Verification

- Toolchains: Windows GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`) and WSL Lavapipe (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `f64=true`, `mesh=true`, `task=true`, `rt_pipe=true`):
  - `entry427_`: **4 passed, 0 failed, 0 ignored** (1.11s)
  - `entry425_`: **4 passed, 0 failed, 0 ignored** (1.34s)
  - `entry422_`: **4 passed, 0 failed, 0 ignored** (0.85s)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `f64=true`, `mesh=true`, `task=true`, `rt_pipe=true`):
  - `entry427_`: **4 passed, 0 failed, 0 ignored** (0.86s)
  - `entry425_`: **4 passed, 0 failed, 0 ignored** (0.56s)
  - `entry422_`: **4 passed, 0 failed, 0 ignored** (0.72s)
