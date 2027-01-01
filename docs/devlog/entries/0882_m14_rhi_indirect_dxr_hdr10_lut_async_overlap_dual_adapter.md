# Entry #882: M14 `al-rhi` Dual-Adapter Indirect DXR Multi-Hitgroup SBT (`AnyHit`/`ClosestHit`/`Miss`), `R10G10B10A2_UNORM` + `Texture1D` LUT Color Grading, `R16G16_FLOAT`/`R16G16B16A16_SNORM` VB + FP16 UAV Sharpen, and 4-Frame Overlapping Async Compute + Direct Timeline Stress E2E

**Date:** 2027-01-01
**Branch:** `entry882-m14-rhi-indirect-dxr-hdr10-lut-async-overlap-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry882_indirect_dxr_hdr10_lut_async_overlap_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Indirect DXR Multi-Hitgroup SBT (`AnyHit`/`ClosestHit`/`Miss`) + 2-Geometry BLAS + 2-Instance TLAS + Primary & Shadow Rays (`entry882_indirect_dxr_multi_hitgroup_anyhit_shadow_dual_adapter`):**
   - Dispatches a `cs_5_0` compute shader that writes `VkTraceRaysIndirectCommandKHR { 8, 8, 1 }` into a device-local indirect arguments buffer.
   - Builds a 2-geometry BLAS (Geometry 0 non-opaque quad `[0,4]x[0,8]`, Geometry 1 opaque quad `[4,7]x[1,7]`) and a 2-instance TLAS with distinct `instanceCustomIndex` (`10`, `20`) and `instanceShaderBindingTableRecordOffset` (`0`, `2`).
   - Packs a 4-hitgroup + 2-miss SBT (`HG0` with checkerboard `AnyHitCutout` invoking `OpIgnoreIntersectionKHR` + `CH0`, `HG1..HG3` with distinct `ClosestHit` tags reading `BuiltIn::InstanceCustomIndexKHR`, `MissPrimary`, and `MissShadow`).
   - Executes `DispatchRaysIndirect` from the device-local buffer, tracing an `8x8` primary ray grid plus secondary angled shadow rays (`Opaque | TerminateOnFirstHit | SkipClosestHit`), confirming exact `64/64` pixel parity (`miss=10, hg0=16, hg1=18, hg2=14, hg3=6, lit=43, shadowed=11`) against a CPU analytical raytracer + zero-leak teardown.

2. **`R10G10B10A2_UNORM` 10-Bit Render Target + `Texture1D` 256-Entry LUT Color Grading (`entry882_hdr10_r10g10b10a2_rtv_and_texture1d_lut_color_grading_dual_adapter`):**
   - Renders a smooth 10-bit RGB gradient (exercising >8-bit 1024-level precision across all three channels) and all four 2-bit alpha bands (`0, 1, 2, 3`) into a `64x64` `DXGI_FORMAT_R10G10B10A2_UNORM` RTV.
   - Reads back raw bit-packed 32-bit words (`r10 | g10<<10 | b10<<20 | a2<<30`) and verifies exact `4096/4096` 10-bit RGB (`max_10bit_diff=0 LSB`) and exact 2-bit alpha band counts (`[1024, 1024, 1024, 1024]`).
   - Transitions the 10-bit RTV to `PIXEL_SHADER_RESOURCE` and grades it through a 256-entry `Texture1D` LUT (non-linear S-curve + warm/cool channel curves) into `R8G8B8A8_UNORM`, confirming `4096/4096` pixel parity (`max_diff=1 LSB`) + zero-leak teardown.

3. **Half-Float Vertex Input (`R16G16_FLOAT` Positions + `R16G16B16A16_SNORM` Normals/Colors) + `R16G16B16A16_FLOAT` UAV Compute Sharpening Filter (`entry882_fp16_snorm16_vb_and_fp16_uav_sharpen_dual_adapter`):**
   - Packs vertex positions in IEEE-754 binary16 (`DXGI_FORMAT_R16G16_FLOAT`) and signed attributes in normalized `i16` (`DXGI_FORMAT_R16G16B16A16_SNORM`, including negative and positive channels).
   - Renders four distinct signed-color quadrants into a `64x64` `R16G16B16A16_FLOAT` RTV, then dispatches a 5-tap Laplacian sharpening compute shader (`2*c - 0.25*(l+r+u+d)`) into an `RWTexture2D<float4>` (`R16G16B16A16_FLOAT`).
   - Reads back both pre-filter and post-filter FP16 textures, confirming `4096/4096` parity (`src max_err=0.00048`, `dst max_err=0.00100`, `190` signed HDR boundary overshoot pixels with `|v| > 1.05`) + zero-leak teardown.

4. **4-Frame Overlapping Async Compute + Direct Graphics Timeline Pipeline Stress (`entry882_async_compute_direct_4frame_overlap_timeline_stress_dual_adapter`):**
   - Overlaps 4 frames across `D3d12ExecQueueKind::Compute` and `D3d12ExecQueueKind::Direct` so `Compute` generates frame `N+1`'s `R16G16B16A16_FLOAT` height/color field while `Direct` hill-shades and renders frame `N`, synchronized exclusively via monotonic cross-queue `VK_KHR_timeline_semaphore` fence values (`sync_wait: false` until final drain).
   - Verifies `4/4` unique frames (`16384/16384` total pixels, `max_diff=1 LSB`), final timeline values (`compute_fence=4`, `direct_fence=4`), zero race conditions, and zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry882_indirect_dxr_hdr10_lut_async_overlap_dual_adapter.rs`
- `docs/devlog/entries/0882_m14_rhi_indirect_dxr_hdr10_lut_async_overlap_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry882_indirect_dxr_multi_hitgroup_anyhit_shadow_dual_adapter` | PASS (`64/64 exact`, `miss=10 hg0=16 hg1=18 hg2=14 hg3=6 lit=43 shadowed=11`) | PASS (`64/64 exact`, `miss=10 hg0=16 hg1=18 hg2=14 hg3=6 lit=43 shadowed=11`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry882_hdr10_r10g10b10a2_rtv_and_texture1d_lut_color_grading_dual_adapter` | PASS (`r10g10b10a2=4096/4096, max_10bit_diff=0 LSB`, `lut1d_graded=4096/4096, max_diff=1 LSB`) | PASS (`r10g10b10a2=4096/4096, max_10bit_diff=0 LSB`, `lut1d_graded=4096/4096, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry882_fp16_snorm16_vb_and_fp16_uav_sharpen_dual_adapter` | PASS (`src=4096/4096 max_err=0.00048`, `dst=4096/4096 max_err=0.00100 hdr_edge_pixels=190`) | PASS (`src=4096/4096 max_err=0.00048`, `dst=4096/4096 max_err=0.00100 hdr_edge_pixels=190`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry882_async_compute_direct_4frame_overlap_timeline_stress_dual_adapter` | PASS (`frames=4/4, compute_fence=4, direct_fence=4, pixels=16384/16384, max_diff=1 LSB`) | PASS (`frames=4/4, compute_fence=4, direct_fence=4, pixels=16384/16384, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry882_indirect_dxr_hdr10_lut_async_overlap_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.83s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry882_indirect_dxr_hdr10_lut_async_overlap_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.69s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-882`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-882`: passed.
