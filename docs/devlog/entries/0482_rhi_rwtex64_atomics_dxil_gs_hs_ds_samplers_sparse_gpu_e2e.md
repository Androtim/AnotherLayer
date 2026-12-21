# Entry 0482: `VK_EXT_shader_image_atomic_int64` + Sparse 3D/2DArray Wiring & Live RTX 4060 Ti + Lavapipe E2E (`RWTexture` 64-Bit Atomics, Binary DXIL `gs_6_5`/`hs_6_5`/`ds_6_5`, Samplers, Sparse Dynamic Remap)

Date: 2026-12-21
Branch: `entry482-rhi-rwtex64-atomics-dxil-gs-hs-ds-samplers-sparse-gpu-e2e` (base `ca7370e`)
Scope: `crates/al-rhi/**` and `docs/devlog/entries/0482_rhi_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e.md` only (`Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, `crates/al-loader`, and `xtask` untouched).

## Summary

1. **Vulkan `VK_EXT_shader_image_atomic_int64` & `VK_FORMAT_R64_UINT`/`R64_SINT` Storage Image Wiring:**
   - **`crates/al-rhi/src/vulkan.rs`**: Added `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT` (`1_000_234_000`), `VK_FORMAT_R64_UINT` (`110`), `VK_FORMAT_R64_SINT` (`111`), and `VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT`. Queried and enabled `VK_EXT_shader_image_atomic_int64` (`shaderImageInt64Atomics` and `sparseImageInt64Atomics`) plus `sparseResidencyImage3D` (core feature index `47`, gated by `sparseBinding` and `VK_QUEUE_SPARSE_BINDING_BIT`). Exposed `supports_shader_image_int64_atomics()`, `supports_sparse_image_int64_atomics()`, and `supports_sparse_residency_image_3d()` on `VulkanDevice` without altering `VulkanCapabilities`.
   - **`crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`**: Extended `StorageImageScalarKind` with `Uint64` and `Sint64`. Updated `extract_storage_image_kinds_into` to track `OpTypeInt` bit width alongside signedness so 64-bit `Sampled == 2` storage images resolve to `Uint64`/`Sint64`. Extended `storage_image_vk_format_override` to map `DXGI_FORMAT_R32G32_*` (`15..=18`) mutable UAV images to `VK_FORMAT_R64_UINT` (`110`) and `VK_FORMAT_R64_SINT` (`111`). Added unit assertions for the new 64-bit overrides.
   - **`crates/al-rhi/src/d3d12_vk_exec/memory.rs`**: Enabled `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` for concrete 64-bit UAV images (`DXGI_FORMAT_R32G32_UINT` / `R32G32_SINT`) so `R64_UINT`/`R64_SINT` storage image views can be created cleanly.

2. **Sparse `Texture2DArray` & `Texture3D` Reserved Resource Support:**
   - **`crates/al-rhi/src/d3d12_vk_exec/types.rs`**: Added `compute_resource_tiling_for_dim` supporting multi-slice `Texture2DArray` (`subresource = layer * mip_levels + mip`) and `Texture3D` volume tiles (`depth_in_tiles` and 64-bit `8` B/texel formats `9..=18`), keeping `compute_resource_tiling` unchanged.
   - **`crates/al-rhi/src/d3d12_vk_exec/memory.rs`**: Generalized `create_reserved_resource` to `create_reserved_texture_inner`, preserving `image_type`, `depth`, and `array_layers` on `GpuImageRes`, gating 3D sparse images on `supports_sparse_residency_image_3d()`, and propagating `array_layer` and 3D `extent.depth` through `SparseImageState`, `SparseBindTargetDesc`, and `build_sparse_bind_plan`.

3. **New 4-Test Live GPU E2E Suite (`crates/al-rhi/tests/entry482_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e.rs`):**
   - `entry482_rwtex64_int64_image_atomics_gpu_e2e`: Compiles SM 6.6 `cs_6_6` with `RWTexture1D<uint64_t>`, `RWTexture2D<uint64_t>`, and `RWTexture3D<uint64_t>` performing `InterlockedAdd`, `InterlockedMin`, `InterlockedMax`, `InterlockedAnd`, `InterlockedOr`, `InterlockedXor`, `InterlockedExchange`, and `InterlockedCompareExchange` (both hit and miss) using values above `2^32` (including 32-bit carry on `InterlockedAdd`). Verifies exact 64-bit original return values and final texel readbacks (including 3D slice copies at `z=0` and `z=3`).
   - `entry482_dxil_gs65_hs65_ds65_live_gpu_e2e`: Executes binary DXIL `gs_6_5` (2 GS instances via `SV_GSInstanceID`, `SV_PrimitiveID`, dynamic `loadInput`, `emitStream(0)`/`cutStream(0)`, branching) and binary DXIL `hs_6_5` + `ds_6_5` tessellation (triangle patch, dynamic-row `SV_TessFactor`/`SV_InsideTessFactor`, multi-row `PATCHDATA`, Hull-stage `loadPatchConstant` reading `SC_OUTPUT` back into `PATCHDATA.y`, Domain-stage barycentric evaluation) live on GPU. Note: `DXOP_OUTPUT_CONTROL_POINT_ID` in the test uses the real DXIL spec opcode `107` matching `crates/al-shader/src/dxil.rs`.
   - `entry482_samplers_border_aniso_cmp_dynamic_heap_gpu_e2e`: Verifies border colors (`TRANSPARENT_BLACK`, `OPAQUE_BLACK`, `OPAQUE_WHITE` via `VkBorderColor` values `0`, `2`, `4`), address modes (`WRAP`, `MIRROR`, `CLAMP`), anisotropic filtering (`max_aniso = 1..16`), and comparison samplers (`LESS`, `EQUAL`, `GREATER`) in both `cs_6_6` and `ps_6_6`.
   - `entry482_sparse_buffer_tex2darray_tex3d_dynamic_remap_gpu_e2e`: Verifies sparse buffer, sparse `Texture2DArray`, and sparse `Texture3D` tile binding, `CheckAccessFullyMapped` residency readout, and live tile unmap -> remap -> re-sample in place without recreating any resource.

## Verification Matrix

| Check | Target / Toolchain | Result |
| --- | --- | --- |
| `cargo fmt -p al-rhi -- --check` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS |
| `cargo clippy -p al-rhi --tests -- -D warnings` | Windows (`1.98.1-x86_64-pc-windows-gnu`) | PASS (0 errors) |
| `cargo clippy -p al-rhi --tests -j 2 -- -D warnings` | WSL (`rustc 1.100.1`) | PASS (0 errors) |
| `entry482_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 0.85s) |
| `entry480_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e` | NVIDIA GeForce RTX 4060 Ti | PASS (4/4 in 0.66s) |
| `entry482_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`) | PASS (4/4 in 0.63s) |
| `entry480_vrs_depth_clamp_async_overlap_texcopy_gpu_e2e` | WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`) | PASS (4/4 in 0.23s) |

## Detailed Live Adapter Outputs

- **NVIDIA GeForce RTX 4060 Ti (`img_i64_atomic=true sparse=(bind=true buf=true 2d=true 3d=true res=true) aniso=(true, max=16) gs=true tess=true`):**
  - `rwtex64`: `add=0x0000000600000010 min=0x00000004ffffffff max=0x0000000800000001 or=0x0000000f11332244 xor=0x0000000a55555a5a`
  - `dxil_gs_hs_ds`: `gs=(green=2048, blue=2048) tess=(p0=1024, p1=1024)`
  - `samplers`: `max_aniso=16 border=(TB/OB/OW) addr=(WRAP/MIRROR/CLAMP) cmp=(LESS/EQUAL/GREATER)`
  - `sparse_remap`: `tested=(buf=true arr=true 3d=true)`
- **WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8, 256 bits`, same advertised flags):**
  - `rwtex64`: `add=0x0000000600000010 min=0x00000004ffffffff max=0x0000000800000001 or=0x0000000f11332244 xor=0x0000000a55555a5a`
  - `dxil_gs_hs_ds`: `gs=(green=2048, blue=2048) tess=(p0=1024, p1=1024)`
  - `samplers`: `max_aniso=16 border=(TB/OB/OW) addr=(WRAP/MIRROR/CLAMP) cmp=(LESS/EQUAL/GREATER)`
  - `sparse_remap`: `tested=(buf=true arr=true 3d=true)`

## Scope & Files Changed

- `crates/al-rhi/src/vulkan.rs`
- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`
- `crates/al-rhi/src/d3d12_vk_exec/memory.rs`
- `crates/al-rhi/src/d3d12_vk_exec/types.rs`
- `crates/al-rhi/tests/entry482_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e.rs` (new)
- `docs/devlog/entries/0482_rhi_rwtex64_atomics_dxil_gs_hs_ds_samplers_sparse_gpu_e2e.md` (new)
