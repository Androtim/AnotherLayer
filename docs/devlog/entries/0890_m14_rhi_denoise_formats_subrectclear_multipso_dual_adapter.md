# Entry #890: M14 `al-rhi` Dual-Adapter Compute Depth-Aware Joint Bilateral Denoiser, Normalized Texture Format Matrix (`SNORM16`/`UNORM16`/`R8`/`R32F`), Sub-Rect RTV Clear + Independent DSV Depth/Stencil Flag Clears, and 16-Draw Multi-PSO Graphics + Compute Root-Signature Switching Stress E2E

**Date:** 2027-01-01
**Branch:** `entry890-m14-rhi-denoise-formats-subrectclear-multipso-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry890_denoise_formats_subrectclear_multipso_dual_adapter.rs` verifying four real-world D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Depth-Aware Joint Bilateral Denoiser (5x5 Kernel) (`entry890_compute_depth_aware_bilateral_denoiser_dual_adapter`):**
   - Uploads a noisy `64x64` `R8G8B8A8_UNORM` color texture and a sharp 2-plane `R32_FLOAT` depth texture (`z=0.2` left half `x < 32`, `z=0.8` right half `x >= 32`).
   - Dispatches a `cs_6_0` 5x5 spatial + depth + range joint-bilateral compute shader (`[numthreads(8, 8, 1)]`) writing into an `RWTexture2D<float4>` storage image.
   - Verifies exact `4096/4096` pixel parity (`<= 1 LSB` on RTX 4060 Ti, `0 LSB` on Lavapipe) against the CPU bilateral reference, >13.8x interior noise variance reduction (`13.83x` RTX / `13.82x` Lavapipe), preserved sharp depth-edge contrast (`158.3/255` across `x=31` vs `x=32`), and zero-leak teardown.

2. **Normalized Texture Format Coverage Matrix (`entry890_normalized_texture_format_matrix_dual_adapter`):**
   - Uploads deterministic `32x32` textures in `R16G16B16A16_SNORM` (spanning negative and positive signed 16-bit values including `-32768` clamping to `-1.0` and `+32767`), `R16G16_UNORM`, `R8_UNORM`, and `R32_FLOAT`.
   - Samples all four formats in a single fullscreen `ps_6_0` pixel shader using a point clamp sampler into four quadrants of a `64x64` `R8G8B8A8_UNORM` render target.
   - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) against the CPU reference across all four format quadrants + zero-leak teardown.

3. **Sub-Rect `ClearRenderTargetView` + Independent `ClearDepthStencilView` (`CLEAR_FLAG_DEPTH` vs `CLEAR_FLAG_STENCIL`) (`entry890_subrect_rtv_clear_and_independent_dsv_clear_flags_dual_adapter`):**
   - Phase A: Issues full RTV + DSV clears (`depth=0.5, stencil=0x33`), followed by a sub-rect RTV clear on `[16..48, 16..48]`, verifying `1024/1024` interior pixels take the sub-rect color while `3072/3072` exterior pixels remain untouched (`0 LSB`).
   - Phase B: Issues `ClearDsv` with `CLEAR_FLAG_DEPTH` only (`depth=0.9`, canary stencil `0xAA`) and verifies via hardware `LESS` depth + `EQUAL` stencil draws (`z=0.70` pass, `z=0.95` reject) that depth updated to `0.9` while stencil `0x33` survived intact (`4096/4096`, `0 LSB`).
   - Phase C: Issues `ClearDsv` with `CLEAR_FLAG_STENCIL` only (`stencil=0x77`, canary depth `0.1`) and verifies via hardware depth+stencil draws (`z=0.70` with ref `0x77` pass; ref `0x33` reject; `z=0.95` reject) that stencil updated to `0x77` while depth `0.9` survived intact (`4096/4096`, `0 LSB`) + zero-leak teardown.

4. **16-Draw Multi-PSO Graphics + Compute Root-Signature Switching Stress (`entry890_multipso_16draw_gfx_compute_rootsig_stress_dual_adapter`):**
   - Alternates across 4 distinct graphics PSOs and 2 compute PSOs with different root signatures (inline root constants, uniform CBV with per-tile 256-byte offsets, structured buffer SRV/UAV, `Texture2D` SRV, `RWTexture2D` storage image UAV, and sampler combinations) across 16 `16x16` tiles in a single command list submission.
   - Verifies exact `4096/4096` pixel parity (`max_diff=1 LSB`) across all 16 tiles with zero descriptor or binding bleed + zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry890_denoise_formats_subrectclear_multipso_dual_adapter.rs`
- `docs/devlog/entries/0890_m14_rhi_denoise_formats_subrectclear_multipso_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry890_compute_depth_aware_bilateral_denoiser_dual_adapter` | PASS (`4096/4096, max_diff=1 LSB, var_red=13.83x, edge=158.3/255`) | PASS (`4096/4096, max_diff=0 LSB, var_red=13.82x, edge=158.3/255`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry890_normalized_texture_format_matrix_dual_adapter` | PASS (`4096/4096, max_diff=1 LSB, snorm16=1, unorm16=1, r8=1, r32f=1`) | PASS (`4096/4096, max_diff=1 LSB, snorm16=0, unorm16=0, r8=1, r32f=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry890_subrect_rtv_clear_and_independent_dsv_clear_flags_dual_adapter` | PASS (`PhaseA=4096/4096 (1024/3072), PhaseB=4096/4096, PhaseC=4096/4096, 0 LSB`) | PASS (`PhaseA=4096/4096 (1024/3072), PhaseB=4096/4096, PhaseC=4096/4096, 0 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry890_multipso_16draw_gfx_compute_rootsig_stress_dual_adapter` | PASS (`4096/4096 across 16 tiles / 4 gfx + 2 compute PSOs, max_diff=1 LSB`) | PASS (`4096/4096 across 16 tiles / 4 gfx + 2 compute PSOs, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry890_denoise_formats_subrectclear_multipso_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.80s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry890_denoise_formats_subrectclear_multipso_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.52s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-890`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-890`: passed.
