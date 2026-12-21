# Entry #453: Live RTX 4060 Ti and WSL Lavapipe GPU E2E for 8-MRT Independent Blend, Two-Sided Stencil, HDR/sRGB MSAA Resolve and Sub-Box Copies, SM5 Tessellation and Instanced GS, and 64-Frame 3-Queue Timeline Stress

- Date: 2026-12-21
- Branch: `entry453-rhi-mrt8-stencil-hdr-srgb-tess-gs-3queue-gpu-e2e` (base `49d47d7`)
- Scope: `crates/al-rhi/tests/entry453_mrt8_stencil_hdr_srgb_tess_gs_3queue_gpu_e2e.rs` and `docs/devlog/entries/0453_rhi_mrt8_stencil_hdr_srgb_tess_gs_3queue_gpu_e2e.md` only (zero external crates; `Cargo.toml`, `Cargo.lock`, `crates/al-shader`, `crates/al-hle`, `crates/al-runtime`, and `crates/al-loader` untouched; zero `al-rhi/src` defects hit)

## Summary

Added a 4-test live GPU E2E suite in [entry453_mrt8_stencil_hdr_srgb_tess_gs_3queue_gpu_e2e.rs](../../../crates/al-rhi/tests/entry453_mrt8_stencil_hdr_srgb_tess_gs_3queue_gpu_e2e.rs) verifying:

1. **8-MRT simultaneous rendering with `IndependentBlendEnable` + two-sided Stencil** across `RT0..RT7` with distinct blend enable, ops (`ADD`, `SUBTRACT`, `REV_SUBTRACT`, `MIN`, `MAX`), `BLEND_FACTOR` / `INV_BLEND_FACTOR`, and per-RT `ColorWriteMask` (`0xF`, `0x7`, `0xE`, `0x5`), followed by two-sided stencil (`FrontFace` vs `BackFace` `pass_op` `REPLACE` vs `INCR_SAT` and `depth_fail_op` `INVERT` vs `REPLACE`), `StencilWriteMask` (`0x0F` preserving upper nibble `0x30`), `StencilReadMask` (`0x0F` and `0xF0`), and dynamic `SetStencilRef` switches within a single render pass.
2. **HDR and sRGB render targets + 4x MSAA resolve + sub-box `CopyTextureToTextureRegion`** across `R16G16B16A16_FLOAT`, `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, and `R8G8B8A8_UNORM_SRGB`, using per-sample `SV_SampleIndex` shading (`sample_shading_enable = true`, `min_sample_shading = 1.0`). Confirmed HDR values above `1.0` are preserved without clamping, 10-bit RGB and 2-bit alpha resolve accurately, hardware linear-to-sRGB encoding and linear-space MSAA resolve produce `188`/`187` (instead of naive `128`), and sentinel pixels outside the copied sub-box stay untouched.
3. **Hardware Tessellation (`hs_5_0` + `ds_5_0`) + Instanced Geometry Shader (`gs_5_0`)** compiled from real SM5 DXBC containers through `al-shader` to SPIR-V 1.5 and executed live on both adapters. Covered all 6 combinations of `triangle` / `quad` domains and `integer` / `fractional_odd` / `fractional_even` partitioning at tessellation factor `3.5` with non-linear interior bump evaluation (producing distinct interior ring outputs that match identically across RTX 4060 Ti and Mesa Lavapipe), plus an instanced GS (`dcl_gs_instance_count 4`, `vGSInstanceID`, `cut` / `RestartStrip`) emitting 2 disconnected strips per instance with verified black gap rows.
4. **64-frame multi-pass async 3-queue timeline stress** chaining a 4-slot resource ring across `Copy` (upload staging -> device buffer) -> `Compute` (inline frame constant transform) -> `Direct` (fullscreen draw + readback) using monotonic timeline semaphore waits/signals (`192` cross-queue submissions). Proved 64/64 bit-exact frames, zero timeline deadlocks, monotonic `exec_tracker_seqs` (`[64, 64, 64]`), zero pending/deferred/destruction/slab-retire leaks, and flat slab and inline-UBO counts after warmup on both adapters.

No runtime bugs in `crates/al-rhi/src` were encountered during live verification on either adapter.

## Verification

- Windows toolchain: GNU `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`)
- WSL toolchain: Ubuntu (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`)
- `cargo fmt -p al-rhi -- --check`: PASS
- `cargo clippy -p al-rhi --tests -- -D warnings`: PASS (0 warnings, 0 errors)
- **NVIDIA GeForce RTX 4060 Ti** (`vendor=0x10de`, `indep_blend=true`, `tess=true`, `geom=true`, `sample_shading=true`):
  - `entry453_`: **4 passed, 0 failed, 0 ignored** (`0.61s`)
    - `mrt8_stencil`: `mrt8=ok stencil=ok faceA_front=false cols=[[0, 255, 0, 127], [255, 0, 0, 127], [255, 255, 0, 127], [0, 0, 255, 127]]`
    - `hdr_srgb_msaa`: `f16=[2.0, 1.5, 1.0, 0.75] r10=[300, 400, 500, 1] r11=[4.0, 2.0, 1.25] srgb=[188, 63, 139, 127] (exp=[188, 63, 140, 128]) sample_shading=true`
    - `tess_gs`: `tri_integer=[193, 63, 67, 255]`, `tri_frac_odd=[200, 63, 67, 255]`, `tri_frac_even=[203, 63, 67, 255]`, `quad_integer=[252, 129, 126, 255]`, `quad_frac_odd=[211, 129, 126, 255]`, `quad_frac_even=[252, 129, 126, 255]`, `gs_instances=4 restart_strip=ok flipped_y=false`
    - `timeline64`: `64/64 bit-exact frames`, `warm_slabs=4 final_slabs=4`, `warm_slab_bytes=16777216 final_slab_bytes=16777216`, `ubo_free=1/1`, `seqs=[64, 64, 64]`
  - `entry450_`: **4 passed, 0 failed, 0 ignored** (`0.64s`)
- **WSL Mesa Lavapipe** (`llvmpipe (LLVM 21.1.8, 256 bits)`, `vendor=0x10005`, `indep_blend=true`, `tess=true`, `geom=true`, `sample_shading=true`):
  - `entry453_`: **4 passed, 0 failed, 0 ignored** (`0.29s`)
    - `mrt8_stencil`: `mrt8=ok stencil=ok faceA_front=false cols=[[0, 255, 0, 128], [255, 0, 0, 128], [255, 255, 0, 128], [0, 0, 255, 128]]`
    - `hdr_srgb_msaa`: `f16=[2.0, 1.5, 1.0, 0.75] r10=[300, 400, 500, 1] r11=[4.0, 2.0, 1.25] srgb=[187, 63, 139, 128] (exp=[188, 63, 140, 128]) sample_shading=true`
    - `tess_gs`: `tri_integer=[193, 63, 67, 255]`, `tri_frac_odd=[200, 63, 67, 255]`, `tri_frac_even=[203, 63, 67, 255]`, `quad_integer=[252, 129, 126, 255]`, `quad_frac_odd=[211, 129, 126, 255]`, `quad_frac_even=[252, 129, 126, 255]`, `gs_instances=4 restart_strip=ok flipped_y=false`
    - `timeline64`: `64/64 bit-exact frames`, `warm_slabs=3 final_slabs=3`, `warm_slab_bytes=12582912 final_slab_bytes=12582912`, `ubo_free=1/1`, `seqs=[64, 64, 64]`
  - `entry450_`: **4 passed, 0 failed, 0 ignored** (`0.25s`)
