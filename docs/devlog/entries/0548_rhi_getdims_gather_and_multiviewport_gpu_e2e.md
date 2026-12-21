# Entry #548: GetDimensions (12 Resource Types), Texture Gather/GatherCmp, and 4-Viewport GS Routing GPU E2E

Date: 2026-12-21
Branch: `entry548-rhi-getdims-gather-multiviewport-and-4k-sanity-gpu-e2e` (base `a00922e`)

## Summary

Added a new live dual-adapter GPU E2E test suite (`crates/al-rhi/tests/entry548_getdims_gather_and_multiviewport_gpu_e2e.rs`) covering:
1. `GetDimensions` across all 12 resource types in `cs_6_6` (`Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`, `Texture2DMS`, `Texture3D`, `TextureCube`, `TextureCubeArray`, `RWTexture2D`, `RWTexture3D`, `Buffer`, and `RWBuffer`), including mip-level-1 queries and strict zero-leak teardown.
2. `GatherRed`, `GatherGreen`, `GatherBlue`, `GatherAlpha`, and `GatherCmp` (`SamplerComparisonState` with `LESS`) across both `cs_6_6` and `ps_6_6` on deterministic `4x4 RGBA8_UNORM` and `4x4 D32_FLOAT` textures at 4 exact texel-quad centers and 3 depth reference thresholds, verifying exact `(W, Z, Y, X)` footprints and zero leaks.
3. Four simultaneous viewports and four distinct asymmetric per-viewport scissor rects (`SetViewports(4)` + `SetScissors(4)`) driven by `vs_5_0` + `gs_5_0` + `ps_5_0` routing 4 primitives to `SV_ViewportArrayIndex = 0, 1, 2, 3` into a `64x64 RGBA8_UNORM` target, exhaustively checking all 4096 pixels against quadrant colors and sentinel background with zero leaks.

All 3 live GPU E2E tests passed on both NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`, `0x10005:0x0000`) with zero production defects exposed in `crates/al-rhi/`.

## What Was Verified

### Existing `crates/al-rhi/` Paths Audited
- **`d3d12_srv_view_type` & `get_or_create_srv_view_for_id`** (`crates/al-rhi/src/d3d12_vk_exec/ffi.rs`, `memory.rs`): maps `1D`, `1DArray`, `2D`, `2DArray`, `2DMS` (as `VK_IMAGE_VIEW_TYPE_2D`), `3D`, `Cube` (`6` layers), and `CubeArray` (multiple of `6` layers) accurately, preserving exact mip and layer counts for `OpImageQuerySizeLod` and `OpImageQueryLevels`.
- **`resolve_texel_buffer_view`** (`crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`): honors exact byte ranges for `DXGI_FORMAT_R32_UINT` `Buffer`/`RWBuffer` texel buffer views (`68` bytes = `17` elements, `92` bytes = `23` elements).
- **`fill_multi_viewports_and_scissors` & dynamic viewport/scissor binding** (`crates/al-rhi/src/d3d12_vk_exec/submit.rs`): enables `vkCmdSetViewportWithCount` / `vkCmdSetScissorWithCount` when supported, clamping up to 16 viewports and preserving per-viewport asymmetric scissor rects indexed by `SV_ViewportArrayIndex`.

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry548_getdims_gather_and_multiviewport_gpu_e2e.rs`)
- **`entry548_get_dimensions_all_12_resource_types_gpu_e2e`**:
  - Allocates distinct live resources: `Texture1D` (`16`, 3 mips), `Texture1DArray` (`12`, 3 slices, 2 mips), `Texture2D` (`32x16`, 4 mips), `Texture2DArray` (`24x12`, 5 slices, 3 mips), `Texture2DMS` (`20x10`, 4 samples), `Texture3D` (`16x8x4`, 3 mips), `TextureCube` (`8x8`, 3 mips), `TextureCubeArray` (`8x8`, 2 cubes = 12 faces, 2 mips), `RWTexture2D` (`28x14`), `RWTexture3D` (`10x6x4`), `Buffer<uint>` (17 elements), and `RWBuffer<uint>` (23 elements).
  - Runs 42 exact checks in `cs_6_6`, including mip-level-1 queries on `Texture1D`, `Texture2D`, and `Texture3D`, verifying `TextureCubeArray` reports `2` cubes (not 12 faces) and `Buffer`/`RWBuffer` report `17`/`23` elements.
- **`entry548_texture_gather_rgba_and_gather_cmp_gpu_e2e`**:
  - Uploads a deterministic `4x4 RGBA8_UNORM` texture with 16 unique values per channel and a `4x4 D32_FLOAT` texture with 16 distinct depth values spanning `[0.05, 0.95]`.
  - Runs `GatherRed`, `GatherGreen`, `GatherBlue`, `GatherAlpha`, and `GatherCmp` (`LESS`, `ref_z = 0.20, 0.50, 0.80`) at 4 texel-quad centers (`(0.25, 0.25)`, `(0.50, 0.50)`, `(0.75, 0.75)`, `(0.50, 0.25)`) in both `cs_6_6` and `ps_6_6`, verifying exact 4-texel `(W, Z, Y, X)` ordering.
- **`entry548_multi_viewport_4quadrant_gs_array_index_gpu_e2e`**:
  - Binds 4 quadrant viewports covering `64x64` and 4 distinct asymmetric scissors (`[2, 4, 28, 26]`, `[38, 2, 60, 30]`, `[6, 36, 24, 58]`, `[34, 40, 62, 60]`), clears to sentinel `[17, 34, 51, 255]`, and renders 4 triangles through `vs_5_0` + `gs_5_0` + `ps_5_0` routing `SV_ViewportArrayIndex = 0, 1, 2, 3` to red, green, blue, and yellow.
  - Exhaustively verifies all 4096 pixels (`inside=[572, 616, 396, 560]`, `outside=1952`).
- All 3 tests assert zero leaks on teardown (`recycled_slab_stats() == (0, 0)`, `tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- Adapter caps: `discrete=true gs=true multi_vp=true max_vp=16`.
- `entry548_getdims_gather_and_multiviewport_gpu_e2e`: **3 passed, 0 failed** (`1.18s`).
  - `getdims12`: all 12 resource types exact (42 checks).
  - `gather_cmp`: `GatherR/G/B/A` + `GatherCmp(LESS)` exact in `cs_6_6` and `ps_6_6` (4 quads x 3 refs).
  - `multivp4`: `4096/4096` pixels exact (`inside=[572, 616, 396, 560]`, `outside=1952`).
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`WIN_CLIPPY=0`, zero warnings, `1m 11s`).
- `cargo +1.98.1-x86_64-pc-windows-gnu fmt -p al-rhi` followed by `fmt -p al-rhi -- --check`: passed (`WIN_FMT_CHECK=0`).

### WSL (`rustc 1.100.1`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- Adapter caps: `discrete=false gs=true multi_vp=true max_vp=16`.
- `entry548_getdims_gather_and_multiviewport_gpu_e2e`: **3 passed, 0 failed** (`0.42s`).
  - `getdims12`: all 12 resource types exact (42 checks).
  - `gather_cmp`: `GatherR/G/B/A` + `GatherCmp(LESS)` exact in `cs_6_6` and `ps_6_6` (4 quads x 3 refs).
  - `multivp4`: `4096/4096` pixels exact (`inside=[572, 616, 396, 560]`, `outside=1952`).
- `cargo fmt -p al-rhi -- --check`: passed (`FMT_OK`).
- `cargo check -p al-hle -j 2`: passed (`49.63s`, `HLE_OK`, 100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (`55.28s`, `CLIPPY_OK`, zero warnings).

(Note: `cargo fmt -p al-rhi` applied whitespace-only formatting adjustments to `entry548_getdims_gather_and_multiviewport_gpu_e2e.rs` after the initial test runs; `fmt --check`, `check -p al-hle`, and WSL `clippy -p al-rhi --tests` all passed on the formatted file.)

## Scope

Only `crates/al-rhi/tests/entry548_getdims_gather_and_multiviewport_gpu_e2e.rs` and `docs/devlog/entries/0548_rhi_getdims_gather_and_multiviewport_gpu_e2e.md` were added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were left untouched, with zero external crates added.
