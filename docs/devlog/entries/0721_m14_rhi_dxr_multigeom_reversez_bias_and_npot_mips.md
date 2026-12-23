# Entry #721: M14 `al-rhi` Dual-Adapter Verification for Multi-Geometry DXR Alpha-Cutout RayQuery, Reverse-Z Depth Bias Decals, and Odd NPOT `19x13` Full Mip-Chains

**Date:** 2026-12-23
**Branch:** `entry721-m14-rhi-dxr-multigeom-reversez-bias-and-npot-mips`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry721_dxr_multigeom_reversez_bias_and_npot_mips.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). Both adapters report `ray_tracing_supported=true`, and all three tests passed with identical pixel counts, zero teardown leaks, and zero defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry721_dxr_multigeom_blas_candidate_alpha_cutout_gpu_e2e`:** Built a 2-geometry BLAS with Geometry 0 as a non-opaque front quad at `z = 0.3` (`opaque: false`) and Geometry 1 as an opaque back quad at `z = 0.7` (`opaque: true`) covering an asymmetric `24x22` region (`[4/32..28/32] x [4/32..26/32]`) so no pixel center falls on the shared diagonal or the `0.35` threshold. Traced a `32x32` ray grid with a SPIR-V 1.4 `SPV_KHR_ray_query` compute shader that inspects candidate non-opaque triangle hits on Geometry 0 and confirms only those with `barycentrics.x > 0.35`, letting rejected rays punch through to opaque Geometry 1 behind it. Verified exact `CommittedGeometryIndex()` (`0` vs `1` vs miss), `CommittedRayT()` (`0.3` vs `0.7`), and barycentrics across all `1024/1024` pixels (`geom0_cutout_hits=232, geom1_punchthrough_hits=296, misses=496`). Includes a clean capability-gated fallback verifying `ErrorKind::Unsupported` without leaks on adapters lacking hardware ray query support.
2. **`entry721_reversez_depth_bias_coplanar_decals_gpu_e2e`:** Rendered a full-screen blue base plane at `z = 0.5` into a `64x64` `R8G8B8A8_UNORM` + `D32_FLOAT` Reverse-Z target (cleared to `0.0`, `GREATER_EQUAL` with depth writes enabled). Then drew a left-half green coplanar decal at `z = 0.5` with positive Reverse-Z rasterizer depth bias (`depth_bias = +500`, `slope_scaled_depth_bias = +1.0`, compare `GREATER`) and a right-half red coplanar quad at `z = 0.5` with negative Reverse-Z depth bias (`depth_bias = -500`, `slope_scaled_depth_bias = -1.0`, compare `GREATER`). Verified `100%` exact pixels (`left_green=2048, right_blue=2048, total=4096`) with zero z-fighting on both adapters.
3. **`entry721_npot_19x13_full_mipchain_rgba8_and_bc7_gpu_e2e`:** Uploaded all 5 mip levels (`19x13 -> 9x6 -> 4x3 -> 2x1 -> 1x1`) of both an `R8G8B8A8_UNORM` texture (unique per-texel colors across every row and column) and a `BC7_UNORM` texture (Mode 6 solid blocks with unique per-block colors and block-rounded mip tails down to `1x1`) using 256-byte row-pitch alignment. Sampled every texel of every mip `0..=4` via `SampleLevel` in a compute shader into a `32x32` `RGBA32F` atlas and verified exact readback across all `316/316` RGBA8 texels (`max_diff=0`) and all `316/316` BC7 texels (`max_diff=0`) with zero row-pitch drift.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry721_dxr_multigeom_reversez_bias_and_npot_mips.rs`
- `docs/devlog/entries/0721_m14_rhi_dxr_multigeom_reversez_bias_and_npot_mips.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry721_dxr_multigeom_blas_candidate_alpha_cutout_gpu_e2e` | PASS (`geom0=232, geom1=296, miss=496`) | PASS (`geom0=232, geom1=296, miss=496`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry721_reversez_depth_bias_coplanar_decals_gpu_e2e` | PASS (`left_green=2048, right_blue=2048`) | PASS (`left_green=2048, right_blue=2048`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry721_npot_19x13_full_mipchain_rgba8_and_bc7_gpu_e2e` | PASS (`rgba8=316/316, bc7=316/316 max_diff=0`) | PASS (`rgba8=316/316, bc7=316/316 max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 14s).
  - `cargo test -p al-rhi --test entry721_dxr_multigeom_reversez_bias_and_npot_mips -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.62s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry721_dxr_multigeom_reversez_bias_and_npot_mips -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.39s).
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (3m 44s).
  - `cargo run -p xtask -- policy`: `PASS (1356 files scanned under /mnt/d/AnotherLayer-wt-721)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-721)`.
