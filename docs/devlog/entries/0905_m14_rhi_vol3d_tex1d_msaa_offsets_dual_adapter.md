# Entry #905: M14 `al-rhi` Dual-Adapter Compute `RWTexture3D` Volume Raymarch, `Texture1DArray` Palette LUT + `R16_FLOAT`/`R32G32_FLOAT`, `COPY` -> `DIRECT` Timeline + 4x MSAA Edge Resolve + Sub-Rect Crop, and Shared VB/IB/Instance Non-Zero Offset Draws E2E

**Date:** 2027-01-01
**Branch:** `feat/entry905-m14-gpu-vol3d-tex1d-msaa-offsets`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry905_vol3d_tex1d_msaa_offsets_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute `RWTexture3D` Volume Population + Trilinear Raymarch (`entry905_vol3d_compute_raymarch_dual_adapter`):**
   - Dispatches a compute shader (`[numthreads(4, 4, 4)]`, `(4, 4, 4)` groups) to populate a `16x16x16` `RWTexture3D<float4>` (`R8G8B8A8_UNORM`) with concentric colored density shells (warm red-orange core, emerald middle shell, cool blue outer shell, and empty exterior).
   - Transitions the 3D volume from `UNORDERED_ACCESS` to `PIXEL_SHADER_RESOURCE` and executes a `64x64` pixel-shader raymarch stepping 32 samples along Z with trilinear `Texture3D::SampleLevel` and front-to-back alpha compositing over a dark backdrop.
   - Verifies distinct core center, emerald mid-shell, blue outer-shell, and dark background pixels, full 4096-pixel parity against a CPU trilinear volume raymarch reference (`max_diff=2`, `over_tol=0`), and zero-leak teardown.

2. **`Texture1DArray` 4-Slice Palette LUT + `R16_FLOAT` / `R32G32_FLOAT` Formats (`entry905_tex1d_array_palette_r16f_r32g32f_dual_adapter`):**
   - Populates a `64x1x4` `Texture1DArray` (`R8G8B8A8_UNORM`) via four per-slice `CopyBufferToTexture` uploads with four mutually distinct palette ramps (slices 0..3).
   - Pass 1 renders MRTs into `64x64` `R16_FLOAT` (normalized palette lookup coordinate) and `R32G32_FLOAT` (quadrant slice index plus high-precision row/column gain) targets.
   - Pass 2 samples `Texture1DArray` (`slices 0..3`), `R16_FLOAT` SRV, and `R32G32_FLOAT` SRV into a 4-quadrant `R8G8B8A8_UNORM` target.
   - Verifies `R16_FLOAT` precision (`max_r16_err=0.000000`), `R32G32_FLOAT` precision (`max_r32_err=0.00000000`), exact 4-slice quadrant isolation, full 4096-pixel parity (`max_rgb_diff=1`), and zero-leak teardown.

3. **`COPY` -> `DIRECT` Timeline + 4x MSAA Edge Resolve + Sub-Rect Crop (`entry905_copy_direct_timeline_msaa4x_resolve_crop_dual_adapter`):**
   - Submits staging-to-device-local vertex and constant buffer uploads on `D3d12ExecQueueKind::Copy` (queue slot 2) signaling a timeline fence (`value = 1`).
   - Waits on the timeline fence on `D3d12ExecQueueKind::Direct` (queue slot 0), renders tilted diagonal foreground triangles into a `64x64` 4x MSAA `R8G8B8A8_UNORM` RTV, resolves to a 1x target via `ResolveSubresource`, and crops a `32x24` sub-rectangle (`[16..48, 20..44]`) into a staging target via `CopyTextureToTextureRegion` (`value = 2`).
   - Verifies pure background (`3124` pixels), pure foreground (`848` pixels), antialiased intermediate edge pixels strictly between background and foreground (`124` full / `44` cropped), bit-for-bit crop alignment across all 768 cropped pixels (`crop_mismatches=0`), and zero-leak teardown.

4. **Shared VB/IB/Instance Buffer with Non-Zero `BaseVertex` / `StartIndex` / `StartInstance` Offsets (`entry905_shared_vb_ib_inst_nonzero_offsets_dual_adapter`):**
   - Packs four distinct quadrant meshes separated by decoy vertices into ONE shared VB, four index runs separated by decoy prefixes into ONE shared IB (`R32_UINT`), and one poison record plus four distinct instance color records into ONE shared per-instance buffer.
   - Executes four `DrawIndexedInstanced` calls with strictly non-zero `BaseVertexLocation` (`3, 9, 16, 21`), `StartIndexLocation` (`4, 13, 22, 33`), and `StartInstanceLocation` (`1, 2, 3, 4`), validating D3D12 `SV_VertexID` (`0..=3`) and `SV_InstanceID` (`0`) semantics on Vulkan inside the vertex shader.
   - Verifies all four quadrant colors, positions, and background margins (`mismatches=0` across all 4096 pixels), plus zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry905_vol3d_tex1d_msaa_offsets_dual_adapter.rs`
- `docs/devlog/entries/0905_m14_rhi_vol3d_tex1d_msaa_offsets_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry905_vol3d_compute_raymarch_dual_adapter` | PASS (`max_diff=2, over_tol=0, center=[89,125,116,255], mid=[27,156,125,255], outer=[31,65,175,255], bg=[20,15,36,255]`) | PASS (`max_diff=2, over_tol=0, center=[89,125,116,255], mid=[28,156,125,255], outer=[31,65,175,255], bg=[20,15,36,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry905_tex1d_array_palette_r16f_r32g32f_dual_adapter` | PASS (`max_r16_err=0.000000, max_r32_err=0.00000000, max_rgb_diff=1`) | PASS (`max_r16_err=0.000000, max_r32_err=0.00000000, max_rgb_diff=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry905_copy_direct_timeline_msaa4x_resolve_crop_dual_adapter` | PASS (`slots=(2,0), fence=2, full=(bg:3124,fg:848,aa_edge:124), crop=(bg:278,fg:446,aa_edge:44), crop_mismatches=0`) | PASS (`slots=(2,0), fence=2, full=(bg:3124,fg:848,aa_edge:124), crop=(bg:278,fg:446,aa_edge:44), crop_mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry905_shared_vb_ib_inst_nonzero_offsets_dual_adapter` | PASS (`bv(3,9,16,21) si(4,13,22,33) inst(1,2,3,4), mismatches=0`) | PASS (`bv(3,9,16,21) si(4,13,22,33) inst(1,2,3,4), mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry905_vol3d_tex1d_msaa_offsets_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.39s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry905_vol3d_tex1d_msaa_offsets_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`1.45s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
