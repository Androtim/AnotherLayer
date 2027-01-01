# Entry #893: M14 `al-rhi` Dual-Adapter Compute 4-Bit Stable Radix-Sort (256 Elements), 2-Pass Separable `R32G32B32A32_FLOAT` 7-Tap Gaussian Blur, Odd-Dimension (`13x17`, `37x29`) `CopyTextureRegion` 256-Byte Pitch Alignment Parity, and Rasterizer Cull-Mode / Winding / Wireframe State Matrix E2E

**Date:** 2027-01-01
**Branch:** `entry893-m14-rhi-radix-blur-oddpitch-cullwire-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry893_radix_blur_oddpitch_cullwire_dual_adapter.rs` verifying four real-world D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute 4-Bit Stable Radix-Sort Multi-Pass (2 Passes Covering 8-Bit Keys over 256 Elements) (`entry893_compute_4bit_radix_sort_256_dual_adapter`):**
   - Uploads 256 deterministic `(key, payload)` pairs spanning 8-bit keys (`0..=255`) with 143 deliberate duplicate-key adjacencies and boundary keys (`0x00`, `0x0F`, `0xF0`, `0xFF`) to exercise stability across passes.
   - Executes two 4-bit radix passes (`shift=0` for bits `0..3`, then `shift=4` for bits `4..7`), each dispatching histogram (`[numthreads(256, 1, 1)]` with `groupshared` `InterlockedAdd`) -> UAV barrier -> exclusive prefix sum (`[numthreads(16, 1, 1)]`) -> UAV barrier -> parallel per-bucket stable scatter (`[numthreads(16, 1, 1)]`) -> UAV barrier.
   - Verifies exact `256/256` stably sorted `(key, payload)` parity against CPU stable radix sort across all 143 duplicate-key pairs + zero-leak teardown.

2. **2-Pass Separable `R32G32B32A32_FLOAT` 7-Tap Gaussian Blur (`entry893_separable_fp32_gaussian_blur_dual_adapter`):**
   - Uploads a sharp impulse (`+16.0`, `-8.0`) + multi-channel step pattern (spanning HDR and negative FP32 values) to a `64x64` `R32G32B32A32_FLOAT` texture.
   - Executes a horizontal 7-tap `cs_6_0` Gaussian pass into an intermediate `R32G32B32A32_FLOAT` UAV texture, transitions UAV -> SRV, and executes a vertical 7-tap `cs_6_0` Gaussian pass into the output `R32G32B32A32_FLOAT` UAV texture.
   - Verifies exact floating-point parity across all `4096 * 4 = 16384` floats (`max_err=2.38e-7` on RTX 4060 Ti, `0.00e0` on Lavapipe, well below the `1e-4` threshold) + zero-leak teardown.

3. **Odd-Dimension (`13x17` and `37x29`) `CopyTextureRegion` Upload + GPU Pass + Readback 256-Byte Row Pitch Stress (`entry893_odd_dim_copy_texture_region_pitch_parity_dual_adapter`):**
   - Uploads non-power-of-two odd-width `R8G8B8A8_UNORM` textures (`13x17` with 204 bytes/row padding and `37x29` with 108 bytes/row padding) using D3D12 256-byte row-pitch alignment with poison padding bytes (`0xDE, 0xAD, 0xBE, 0xEF`) in staging slack.
   - Executes a `cs_6_0` channel-swizzle + invert compute pass, reads back with 256-byte row pitch, and verifies `1294/1294` (`221 + 1073`) exact `0 LSB` pixel parity with zero cross-row stride drift or poison leakage + zero-leak teardown.

4. **Rasterizer State Matrix (`CULL_MODE_NONE` / `FRONT` / `BACK` x `FrontCounterClockwise = false/true` + `FILL_MODE_WIREFRAME`) (`entry893_rasterizer_cull_winding_wireframe_matrix_dual_adapter`):**
   - Renders CW and CCW colored triangles across 4 quadrants of a `64x64` `R8G8B8A8_UNORM` render target under all 6 cull/winding combinations (`24/24` quadrant-state cells verified).
   - Renders a large centered Cyan triangle with `D3D12_FILL_MODE_WIREFRAME` (skipping only the wireframe sub-check when an adapter lacks `fillModeNonSolid`), verifying a 100% hollow `9x9` interior around the centroid and `156` lit outline pixels (`45` along the bottom edge) + zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry893_radix_blur_oddpitch_cullwire_dual_adapter.rs`
- `docs/devlog/entries/0893_m14_rhi_radix_blur_oddpitch_cullwire_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry893_compute_4bit_radix_sort_256_dual_adapter` | PASS (`exact=256/256, stable_dup_pairs=143`) | PASS (`exact=256/256, stable_dup_pairs=143`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry893_separable_fp32_gaussian_blur_dual_adapter` | PASS (`floats=16384/16384, max_err=2.38e-7, center_r=1.8673, diag_r=1.1028`) | PASS (`floats=16384/16384, max_err=0.00e0, center_r=1.8673, diag_r=1.1028`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry893_odd_dim_copy_texture_region_pitch_parity_dual_adapter` | PASS (`13x17 + 37x29 = 1294/1294 exact 0-LSB pixels`) | PASS (`13x17 + 37x29 = 1294/1294 exact 0-LSB pixels`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry893_rasterizer_cull_winding_wireframe_matrix_dual_adapter` | PASS (`cull_winding=24/24 cells, wireframe hollow_9x9=0px, edge_px=156, bottom_edge=45`) | PASS (`cull_winding=24/24 cells, wireframe hollow_9x9=0px, edge_px=156, bottom_edge=45`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry893_radix_blur_oddpitch_cullwire_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`1.15s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry893_radix_blur_oddpitch_cullwire_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.54s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-893`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-893`: passed.
