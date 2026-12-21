# Entry #535: Live Indirect Dispatch-to-Draw, BC Mip Tails + sRGB Round-Trip, and DXR 8-Frame Dynamic TLAS GPU E2E

Date: 2026-12-21
Branch: `entry535-rhi-indirect-dispatch-bc-srgb-and-dxr-tlas-update-gpu-e2e` (base `6866798`)

## Summary

Added a new live GPU E2E suite (`crates/al-rhi/tests/entry535_indirect_dispatch_bc_srgb_dxr_tlas_gpu_e2e.rs`) covering three end-to-end `al-rhi` execution paths across both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`):

1. A 3-pass GPU-driven indirect pipeline (`cs_6_6` append list + indirect dimensions -> `DispatchIndirect` synthesizing vertices, 16-bit/32-bit index buffers, and `DrawIndexedIndirect` arguments -> `DrawIndexedIndirect` into `RGBA8_UNORM`).
2. Block-compressed `BC1_UNORM`, `BC3_UNORM`, `BC5_UNORM`, and `BC7_UNORM` 5-level mip chains (`16x16` down to `1x1` tails, testing both 256-byte aligned and tight block row pitches) sampled in both `cs_6_6` and `ps_6_6`, plus an `RGBA8_UNORM_SRGB` hardware linear-to-sRGB encode and sRGB-to-linear decode round-trip into `RGBA16_FLOAT`.
3. Inline `RayQuery` in `cs_6_6` over a 2-instance dynamic TLAS updated in-place across 8 frames on a `16x16` ray grid, including overlapping depth-order swaps, moving hit masks, `CommittedInstanceID()`, `CommittedPrimitiveIndex()`, ray distance, and barycentrics.

All 3 tests passed on both adapters with `0` bytes steady-state VRAM growth on the 8-frame TLAS loop, zero leaks on teardown, and zero production bugs exposed under `crates/al-rhi/src/`.

## What Changed

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry535_indirect_dispatch_bc_srgb_dxr_tlas_gpu_e2e.rs`)
- **`entry535_dispatch_indirect_to_draw_indexed_indirect_gpu_e2e`**:
  - **Pass 1 (`cs_6_6`)**: 4 threads append distinct entries (`0x5350_0000 | (lane * 17)`) via `InterlockedAdd`, synchronize with `GroupMemoryBarrierWithGroupSync()`, and write GPU-computed dispatch dimensions `(4, 1, 1)` into `DISPATCH_ARGS`.
  - **Pass 2 (`DispatchIndirect`)**: consumes `DISPATCH_ARGS` from Pass 1, verifies Pass 1's append list and counter (`4`), and dynamically writes 12 vertices (`0..5` for Draw B, `6..11` for Draw A), an `R16_UINT` index buffer with 2 leading `0xFFFF` sentinel entries, an `R32_UINT` index buffer with 3 leading `99` sentinel entries, and two 20-byte `DrawIndexedIndirect` argument records:
    - Draw A (`R16_UINT`): `index_count=6, instance_count=1, first_index=2, base_vertex=+6, first_instance=17`.
    - Draw B (`R32_UINT`): `index_count=6, instance_count=1, first_index=3, base_vertex=-6, first_instance=29`.
  - **Pass 3 (`DrawIndexedIndirect`)**: clears a `32x16` `RGBA8_UNORM` target and renders both draws encoding vertex color `(R, G)` and `SV_InstanceID` (`B`). Verifies all `512/512` pixels exactly against the CPU reference (`counts=[136, 120, 136, 120]`), verifies readback of counter/dispatch args/append entries/draw args, and asserts zero leaks on teardown.
- **`entry535_bc1_bc3_bc5_bc7_mip_tails_and_srgb_gamma_gpu_e2e`**:
  - Uploads deterministic pre-encoded 5-level mip chains (`16x16` -> `8x8` -> `4x4` -> `2x2` -> `1x1`) for `BC1_UNORM` (256-byte aligned pitch), `BC3_UNORM` (256-byte aligned pitch), `BC5_UNORM` (tight pitch), and `BC7_UNORM` Mode 6 (tight pitch, including odd `P-bit=1` in the `1x1` tail).
  - Samples every mip level (`0..4`) via `SampleLevel` in both `cs_6_6` (`RWStructuredBuffer<float4>`) and `ps_6_6` (`RGBA8_UNORM` render target), verifying RGB/RG/A values within `+-2` UNORM on every mip including `2x2` and `1x1` tails.
  - Renders 8 known linear `float4` samples (including `0.214` and linear alpha `0.50`) into an `RGBA8_UNORM_SRGB` target, reads back raw sRGB bytes to verify hardware linear-to-sRGB encoding (`+-1` byte, linear alpha preserved), then samples that texture in a second `ps_6_6` pass into `R16G16B16A16_FLOAT` and verifies decoded linear values match within `0.01`.
  - Asserts zero leaks on teardown.
- **`entry535_dxr_dynamic_tlas_8frame_transform_update_gpu_e2e`**:
  - Checks `supports_hardware_ray_query()` (cleanly skips with a note if an adapter lacks `VK_KHR_ray_query` + `VK_KHR_acceleration_structure`; both RTX 4060 Ti and Mesa Lavapipe 21.1.8 reported `rq=true` and executed all 8 frames).
  - Builds a 2-triangle unit-quad BLAS (`ALLOW_UPDATE | PREFER_FAST_TRACE`) and a 2-instance TLAS, then runs 8 frames (`frame 0` build + `frames 1..7` in-place `PERFORM_UPDATE`) translating and scaling both quads (`4x4`), changing `InstanceID`s (`100..207`), and swapping depth order on overlapping frames (`3` and `4`).
  - Traces inline `RayQuery<RAY_FLAG_FORCE_OPAQUE>` in `cs_6_6` across a `16x16` grid using fractional ray offsets `(0.35, 0.27)` so no ray lands on a triangle diagonal, verifying exact hit masks (`hits=32` disjoint, `hits=28` overlapping), `CommittedInstanceID()`, `CommittedPrimitiveIndex()`, `CommittedRayT()` (`< 1e-3`), and `CommittedTriangleBarycentrics()` (`< 1e-3`) on all `256/256` rays every frame.
  - Asserts `0` bytes VRAM growth across steady frames (`tracked_bytes=90624` constant across frames `0..7`) and zero leaks on teardown (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).

### Production Code Findings
- No production bugs were exposed in `crates/al-rhi/src/`.
- Initial test-side authoring mistakes corrected before final verification:
  - Test 1 initially omitted `gfx_pso.vs_inputs` (required by `build_vertex_input_descs`) and assumed Vulkan `+Y down` instead of the executor's D3D12 `+Y up` viewport flip.
  - Initial `Sampler` binding literal used `[0.0; 4]` instead of `border_color: 0, custom_border_rgba: None`, and called `query_rt_as_prebuild_info_with_flags` instead of `query_rt_as_prebuild_info_geoms_with_flags`.
  - Fixed two minor clippy lints in the new test file (`clone_on_copy` and `needless_lifetimes`).

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`WIN_CLIPPY_EXIT=0`, `7.37s`).
- `entry535_indirect_dispatch_bc_srgb_dxr_tlas_gpu_e2e`: **3 passed, 0 failed** (`WIN_TEST_EXIT=0`, `0.62s`).
  - `BC1_UNORM` (aligned), `BC3_UNORM` (aligned), `BC5_UNORM` (tight), `BC7_UNORM` (tight) 5-mip tails verified in `cs_6_6` and `ps_6_6` (`+-2` UNORM).
  - `RGBA8_UNORM_SRGB` round-trip: `0.214 -> 128 -> 0.2158`, alpha `0.50 -> 127`.
  - `indirect_dispatch_to_draw_indexed_indirect`: `512/512` exact pixels (`counts=[136, 120, 136, 120]`).
  - `dxr_tlas_8frame`: all 8 frames `256/256` rays verified (`hits=32/32/32/28/28/32/32/32`, `tracked_bytes=90624` constant, zero leaks).

### WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`0.58s`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`17.21s`, zero warnings).
- `entry535_indirect_dispatch_bc_srgb_dxr_tlas_gpu_e2e`: **3 passed, 0 failed** (`0.48s`).
  - `BC1_UNORM` (aligned), `BC3_UNORM` (aligned), `BC5_UNORM` (tight), `BC7_UNORM` (tight) 5-mip tails verified in `cs_6_6` and `ps_6_6` (`+-2` UNORM).
  - `RGBA8_UNORM_SRGB` round-trip: `0.214 -> 127 -> 0.2130`, alpha `0.50 -> 128`.
  - `indirect_dispatch_to_draw_indexed_indirect`: `512/512` exact pixels (`counts=[136, 120, 136, 120]`).
  - `dxr_tlas_8frame`: all 8 frames `256/256` rays verified (`hits=32/32/32/28/28/32/32/32`, `tracked_bytes=90624` constant, zero leaks).

## Scope

Only `crates/al-rhi/tests/entry535_indirect_dispatch_bc_srgb_dxr_tlas_gpu_e2e.rs` and `docs/devlog/entries/0535_rhi_indirect_dispatch_bc_srgb_and_dxr_tlas_gpu_e2e.md` were added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
