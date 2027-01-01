# Entry #895: M14 `al-rhi` Dual-Adapter Compute SSAO Depth Occlusion, `BC4_UNORM` & `BC5_UNORM` Normal-Map Sampling Parity, Placed Multi-Mip Texture Heap Upload + `SampleLevel`, and 64-Draw Dynamic Root-CBV Offset Grid E2E

**Date:** 2027-01-01
**Branch:** `entry895-m14-rhi-ssao-bc4bc5-placedmip-64draw-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry895_ssao_bc4bc5_placedmip_64draw_dual_adapter.rs` verifying four real-world D3D12-on-Vulkan GPU pipelines end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute SSAO Hemispherical Depth-Buffer Occlusion Pass (`entry895_compute_ssao_depth_occlusion_dual_adapter`):**
   - Renders a recessed `[16, 48) x [16, 48)` box cavity (`z=0.85` floor surrounded by `z=0.35` raised walls and outer plane) into a `64x64` `R32_TYPELESS` (`D32_FLOAT` DSV) depth buffer via a depth-only graphics PSO.
   - Transitions `DEPTH_WRITE` -> `NON_PIXEL_SHADER_RESOURCE`, binds the depth target as an `R32_FLOAT` `Texture2D<float>` SRV, and runs an 8-tap `cs_6_0` hemispherical SSAO shader reconstructing view-space positions and accumulating range-weighted depth occlusion.
   - Verifies exact `4096/4096` pixel parity (`max_err=0 LSB` on both adapters) against CPU SSAO reference, confirming darkened corner crevices (`181`) < cavity edges (`210`) < open plane and cavity center (`255`) + zero-leak teardown.

2. **`BC4_UNORM` & `BC5_UNORM` Block-Compressed Normal-Map Sampling Parity (`entry895_bc4_bc5_normal_map_sampling_parity_dual_adapter`):**
   - Encodes deterministic `16x16` `BC4_UNORM` (single-channel height/AO covering 8 mode-8 `a0 > a1` blocks and 8 mode-6 `a0 <= a1` blocks including `0.0`/`1.0` extremes) and `BC5_UNORM` (2-channel tangent-space normal map) textures in pure Rust.
   - Uploads both via 256-byte row-pitch `CopyBufferToTexture`, reconstructs `normal.z = sqrt(saturate(1 - nx^2 - ny^2))` and directional dot-product lighting (`saturate(dot(n, l))`) in a `ps_6_0` pixel shader, and verifies all `256/256` pixels (`1024/1024` channels) within `<= 1 LSB` against a pure-Rust CPU BC4/BC5 decoder reference + zero-leak teardown.

3. **Placed Multi-Mip Texture (`64x64`, 4 Mips) on Explicit D3D12 Heap + Per-Mip Upload & `SampleLevel` (`entry895_placed_multimip_texture_heap_samplelevel_dual_adapter`):**
   - Allocates a 2 MiB `D3D12_HEAP_TYPE_DEFAULT` heap via `create_heap`, creates a 4-mip placed `64x64` `R8G8B8A8_UNORM` texture at a 64 KiB aligned offset (`65536`), uploads distinct solid colors to mips `0..=3` via 4 per-mip `CopyBufferToTexture` calls, and samples all 4 mips via `SampleLevel` into 4 quadrants of a `64x64` RTV.
   - Verifies exact `4096/4096` (`0 LSB`) pixel parity + clean placed-resource and heap teardown (`mat_res=0, mat_heaps=0`).

4. **64-Draw Dynamic Root-CBV Offset Tile Grid (`8x8` Tiles in One Command List) (`entry895_64draw_dynamic_root_cbv_offset_grid_dual_adapter`):**
   - Renders an `8x8` grid of 64 uniquely colored `8x8`-pixel tiles in a single render pass by advancing 256-byte aligned `UniformBuffer` CBV offsets (`0..64 * 256`) across all 64 draws in one command list.
   - Verifies all `64/64` tiles (`4096/4096` pixels) match exact expected RGBA colors (`0 LSB`) with zero descriptor-pool exhaustion and zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry895_ssao_bc4bc5_placedmip_64draw_dual_adapter.rs`
- `docs/devlog/entries/0895_m14_rhi_ssao_bc4bc5_placedmip_64draw_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry895_compute_ssao_depth_occlusion_dual_adapter` | PASS (`pixels=4096/4096, max_err=0 LSB, corner=181, edge=210, center=255, outer=255`) | PASS (`pixels=4096/4096, max_err=0 LSB, corner=181, edge=210, center=255, outer=255`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry895_bc4_bc5_normal_map_sampling_parity_dual_adapter` | PASS (`pixels=256/256, channels=1024/1024, max_err=1 LSB, mode8=8, mode6=8`) | PASS (`pixels=256/256, channels=1024/1024, max_err=1 LSB, mode8=8, mode6=8`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry895_placed_multimip_texture_heap_samplelevel_dual_adapter` | PASS (`exact=4096/4096 pixels across 4 mips at heap_offset=65536`) | PASS (`exact=4096/4096 pixels across 4 mips at heap_offset=65536`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry895_64draw_dynamic_root_cbv_offset_grid_dual_adapter` | PASS (`tiles=64/64, exact=4096/4096 pixels across 64 256B-aligned CBV offsets`) | PASS (`tiles=64/64, exact=4096/4096 pixels across 64 256B-aligned CBV offsets`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry895_ssao_bc4bc5_placedmip_64draw_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`1.21s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry895_ssao_bc4bc5_placedmip_64draw_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`0.29s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-895`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-895`: passed.
