# Entry #531: Live MSAA 4x Resolve, Multi-Mip Subresource Copies, and 64-Texture Bindless Rotation GPU E2E

## Summary

Added a live hardware and software Vulkan end-to-end test suite (`crates/al-rhi/tests/entry531_msaa_resolve_mip_array_bindless64_gpu_e2e.rs`) covering 4x MSAA color/depth rendering with `SV_SampleIndex`, `SV_Coverage`, diagonal anti-aliasing, and `ResolveSubresource`; multi-mip `Texture2DArray`, `TextureCube`, and `Texture3D` uploads plus `CopyTextureToTextureRegion` sub-region copies sampled in both `cs_6_6` and `ps_6_6`; and 64 dynamically indexed `Texture2D` SRVs rotated across 12 frames with mid-run texture destruction and recreation. All 3 tests passed on both NVIDIA GeForce RTX 4060 Ti and WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`) with zero VRAM growth on RTX 4060 Ti and zero leaks on teardown. No bugs were exposed in `crates/al-rhi/src/`, so no production code changes were required.

## What Changed

### New Live GPU E2E Suite (`crates/al-rhi/tests/entry531_msaa_resolve_mip_array_bindless64_gpu_e2e.rs`)
- **`entry531_msaa4x_resolve_and_sample_coverage_gpu_e2e`**:
  - Creates a `64x64` `RGBA8_UNORM` 4x MSAA color target, a `64x64` `D32_FLOAT` 4x MSAA depth target, and a `64x64` single-sample resolve target.
  - Renders an upper-left depth stack (solid green at `z = 0.6`, closer blue winner at `z = 0.3`, rejected magenta at `z = 0.9`), an upper-right cyan diagonal triangle producing 32 partial-coverage anti-aliased edge pixels, and lower-half `ps_6_6` sample-rate shading bands (`with_sample_shading(true, 1.0)`) driving `SV_Coverage` masks (`1/4`, `2/4`, `3/4`) and per-sample `SV_SampleIndex` shading (`4/4` mix).
  - Resolves via `ResolveSubresource` (`vkCmdResolveImage`), reads back the `64x64` image, verifies interior colors, diagonal partial-coverage steps, and all four coverage/sample bands within `+-2` UNORM, and asserts clean teardown (`tracked_allocated_bytes() == 0`, `active_slab_count == 0`, `resident_slab_bytes == 0`, `pending_res_destroys == 0`, `pending_slab_retires == 0`).
- **`entry531_mip_chain_2d_array_cube_3d_subresource_copies_gpu_e2e`**:
  - Uploads unique RGBA marker colors into `Texture2DArray` (`16x16`, 4 slices x 4 mips), `TextureCube` (`8x8`, 6 faces x 3 mips), and `Texture3D` (`16x16x8`, 3 mips: packed 8-slice single upload for mip 0 plus per-slice `dst_z` uploads for mips 1 and 2).
  - Executes 4 `CopyTextureToTextureRegion` sub-region copies: same-image cross-slice 2D array (`s2m1 -> s0m1`), cross-image 2D to 2D array (`s3m0`), same-image cross-face cube (`f4m1 -> f1m1`), and same-image cross-z-slice 3D (`m1 z=2..4 -> z=0..2`).
  - Samples all 57 checks (all 16 2D array subresources, 18 cube subresources, 14 3D depth slices, 5 copied destinations, and 4 untouched neighboring texels) in both `cs_6_6` and `ps_6_6`, verifying exact match within `+-1` UNORM and clean teardown.
- **`entry531_bindless_64_textures_12_frame_rotation_gpu_e2e`**:
  - Allocates 64 distinct `4x4 RGBA8_UNORM` `Texture2D` SRVs bound in a `DescriptorArray` and indexed dynamically via `NonUniformResourceIndex` in both `cs_6_6` (writing packed RGBA8 to an `RWStructuredBuffer<uint>`) and `ps_6_6` (writing directly to a `64x1 RGBA8_UNORM` render target).
  - Rotates index permutations using coprime strides across 12 frames while destroying and recreating 16 textures with brand-new IDs and generation colors at frames 3, 6, and 9 to stress deferred descriptor retirement and standby slab recycling.
  - Verifies all 64 outputs every frame in both `cs_6_6` and `ps_6_6` within `+-1` UNORM, asserts `0` bytes VRAM growth on RTX 4060 Ti between frame 4 and frame 11, asserts empty `materialized_ids()`, and asserts clean teardown on both adapters.

### Production Code Findings
- All three test suites passed on the first execution against both RTX 4060 Ti and Mesa Lavapipe. MSAA 4x resolve barriers/layouts, multi-mip 2D array/cube/3D upload strides and `CopyTextureToTextureRegion` offsets, and 64-entry bindless descriptor array rotation with mid-run churn all behaved cleanly, so zero edits under `crates/al-rhi/src/` were needed.

## Verification

### Windows GNU (`cargo +1.98.1-x86_64-pc-windows-gnu`, `NVIDIA GeForce RTX 4060 Ti` `0x10de:0x2803`)
- `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-rhi --test entry531_msaa_resolve_mip_array_bindless64_gpu_e2e -j 2 -- --nocapture`: **3 passed, 0 failed** (0.65s)
  - MSAA 4x: `diag_partial=32 sample=[(63, 0, 127), (62, 1, 127), (61, 2, 127), (60, 3, 127)] cov1/4=[64, 0, 0, 255] cov2/4=[0, 127, 0, 255] cov3/4=[0, 0, 191, 255] sample_idx=[127, 127, 64, 255]`.
  - Subresource copies: 57/57 passed across `cs_6_6` and `ps_6_6`.
  - Bindless 64 VRAM: `frame4=26828800 frame11=26828800 growth=0 is_software=false`.
- `cargo +1.98.1-x86_64-pc-windows-gnu clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 code warnings; only incremental cache hard-link warnings on `D:\`).

### WSL (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `llvmpipe (LLVM 21.1.8, 256 bits)` `0x10005:0x0000`)
- `cargo fmt -p al-rhi -- --check`: passed.
- `cargo check -p al-hle -j 2`: passed (100% public API backwards compatibility).
- `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (0 warnings).
- `cargo test -p al-rhi --test entry531_msaa_resolve_mip_array_bindless64_gpu_e2e -j 2 -- --nocapture`: **3 passed, 0 failed** (0.33s)
  - MSAA 4x: `diag_partial=32 sample=[(63, 0, 128), (62, 1, 128), (61, 2, 128), (60, 3, 128)] cov1/4=[64, 0, 0, 255] cov2/4=[0, 128, 0, 255] cov3/4=[0, 0, 191, 255] sample_idx=[128, 128, 64, 255]`.
  - Subresource copies: 57/57 passed across `cs_6_6` and `ps_6_6`.
  - Bindless 64 VRAM (system RSS reported by Lavapipe): `frame4=1796730880 frame11=1796730880 growth=0 is_software=true`.

## Scope

Only `crates/al-rhi/tests/entry531_msaa_resolve_mip_array_bindless64_gpu_e2e.rs` and `docs/devlog/entries/0531_rhi_msaa4x_resolve_mip_array_and_bindless64_gpu_e2e.md` were added. `crates/al-hle/`, `crates/al-shader/`, `crates/al-runtime/`, `Cargo.toml`, `Cargo.lock`, and `xtask` were untouched, with zero external crates added.
