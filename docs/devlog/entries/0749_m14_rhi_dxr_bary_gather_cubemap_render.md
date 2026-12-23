# Entry #749: M14 `al-rhi` Dual-Adapter Multi-Instance DXR RayQuery, Offset Gather + Typed RWTexture2D, and Dynamic Reflection CubeMap Render-to-Sample

**Date:** 2026-12-23
**Branch:** `entry749-m14-rhi-dxr-bary-gather-cubemap-render`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry749_dxr_bary_gather_and_cubemap_render.rs` verifying three D3D12-to-Vulkan execution paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests executed with zero skips (`ray_tracing_supported=true` on both adapters), passed every pixel, barycentric, gather, and UAV assertion, and tore down with zero memory leaks. No defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry749_dxr_multi_instance_transform_mask_and_barycentrics`:**
   - Built one BLAS right triangle shared by 4 TLAS instances with distinct 3x4 affine transforms (translate+scale, 90-degree Z-rotation, 45-degree Z-rotation, and 180-degree Y-rotation reversing hit-face parity), distinct `InstanceID`s (`10, 20, 30, 40`), distinct Z depths (`rayT = 1.0, 1.5, 2.0, 2.5`), and distinct `InstanceMask` bits (`0x01, 0x02, 0x04, 0x08`).
   - Traced `64x64` inline `RayQuery` rays with selective masks (`0x05` vs `0x0A`) plus a `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` (`0x10`) front-face parity probe, verifying exact `CommittedInstanceID`, `CommittedRayT`, mask isolation, opposite front-face parity on Instance 3, and analytical `CommittedTriangleBarycentrics` (`max_bary_err = 0.000000`) on both RTX 4060 Ti and Lavapipe.
2. **`entry749_gather_offset_typed_rwtex_and_padded_pitch_copy`:**
   - Uploaded a `6x6` `R8G8B8A8_UNORM` source texture and three `6x6` typed UAV textures (`R32G32B32A32_FLOAT`, `R32G32B32A32_UINT`, `R32G32B32A32_SINT`) via `CopyBufferToTexture` with padded `RowPitch = 512` (larger than `Width * Bpp` and filled with poison bytes in row padding).
   - Executed `Texture2D.GatherRed`, `GatherGreen`, `GatherBlue`, and `GatherAlpha` across 5 offset sets (`(0,0)`, `(+1,0)`, `(0,+1)`, `(-1,+1)`, `(+1,-1)`) alongside in-place load-modify-store on `RWTexture2D<float4>`, `RWTexture2D<uint4>`, and `RWTexture2D<int4>` (including negative signed values), then read back with `RowPitch = 512`.
   - Verified all `20/20` 4-texel gather quads and all `36/36` texels for each typed UAV on both adapters.
3. **`entry749_dynamic_reflection_cubemap_render_and_sample_same_submit`:**
   - Created a 6-slice `16x16` `TEXTURECUBE`-compatible `Texture2DArray` (`is_rtv = true`), rendered 6 distinct colored core + channel-rotated border faces via per-slice RTVs (`first_array_slice = 0..6`), transitioned the cubemap from `RENDER_TARGET` to `PIXEL_SHADER_RESOURCE`, and immediately sampled all 6 faces (`+X, -X, +Y, -Y, +Z, -Z`) through a `TextureCube` SRV in a second pass within the same `execute_batch` submission.
   - Verified all `768/768` output pixels (`384/384` center-axis samples and `384/384` tilted border samples) exact on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry749_dxr_bary_gather_and_cubemap_render.rs`
- `docs/devlog/entries/0749_m14_rhi_dxr_bary_gather_cubemap_render.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry749_dxr_multi_instance_transform_mask_and_barycentrics` | PASS (`inst_hits=[276,276,110,276]`, `bg=3040`, `max_bary_err=0.000000`) | PASS (`inst_hits=[276,276,110,276]`, `bg=3040`, `max_bary_err=0.000000`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry749_gather_offset_typed_rwtex_and_padded_pitch_copy` | PASS (`gather=20/20`, `f4/u4/i4=36/36`, `pitch=512`) | PASS (`gather=20/20`, `f4/u4/i4=36/36`, `pitch=512`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry749_dynamic_reflection_cubemap_render_and_sample_same_submit` | PASS (`core=384/384`, `border=384/384`, `faces=6/6`) | PASS (`core=384/384`, `border=384/384`, `faces=6/6`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry749_dxr_bary_gather_and_cubemap_render -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry749_dxr_bary_gather_and_cubemap_render -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-749`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-749`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry749_dxr_bary_gather_and_cubemap_render -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry749_dxr_bary_gather_and_cubemap_render -- --nocapture --test-threads=1`: 3 passed, 0 failed.
