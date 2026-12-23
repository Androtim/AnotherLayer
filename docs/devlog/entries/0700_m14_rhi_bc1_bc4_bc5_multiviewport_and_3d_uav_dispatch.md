# Entry #700: M14 `al-rhi` Dual-Adapter Verification for BC1/BC4/BC5 Upload and Sampling, GS Multi-Viewport and Inset Scissors, and 3D Compute UAV Readback

**Date:** 2026-12-23
**Branch:** `entry700-m14-rhi-bc1-bc4-bc5-multiviewport-and-3d-uav-dispatch`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry700_bc1_bc4_bc5_multiviewport_and_3d_uav_dispatch.rs` and verified it on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). No non-WSI runtime bugs were uncovered in `crates/al-rhi/src/`, so no library source files were modified.

All three integration tests passed on both adapters with zero error and zero leaks on teardown:

1. **Block-Compressed `BC1_UNORM` + `BC4_UNORM` + `BC5_UNORM` Upload and Sampling (`test_entry700_bc1_bc4_bc5_upload_and_sampling`):** Encoded deterministic `16x16` (`4x4` blocks) `BC1_UNORM` (8 bytes/block RGB565 endpoints), `BC4_UNORM` (8 bytes/block 1-channel unsigned red), and `BC5_UNORM` (16 bytes/block 2-channel unsigned RG) textures with distinct values in all four quadrants. Uploaded all three via `CopyBufferToTexture` using 256-byte row-pitch alignment (`row_pitch=256`), sampled them into three horizontal bands (`y in 0..20`, `22..42`, `44..64`) on a `64x64` `R8G8B8A8_UNORM` render target, and verified all 12 quadrant regions (`224` pixels each) plus untouched separator rows (`y in [20, 21, 42, 43]`) with `bc1_max_diff=0`, `bc4_max_diff=0`, `bc5_max_diff=0`, and `gap_max_diff=0` on both adapters.
2. **Geometry Shader Multi-Viewport and Multi-Scissor Routing (`test_entry700_gs_multiviewport_and_inset_scissors`):** Cleared a `64x64` `R8G8B8A8_UNORM` render target to `[12, 24, 36, 255]`, bound 4 quadrant viewports (`[0..32, 0..32]`, `[32..64, 0..32]`, `[0..32, 32..64]`, `[32..64, 32..64]`) and 4 inset scissor rects (`4px` inset on every side inside each quadrant), and drew 4 `POINTLIST` vertices through a `gs_5_0` geometry shader that expanded each point `i` (`0..4`) into a fullscreen quad routed to `SV_ViewportArrayIndex = i` with a unique color per quadrant. Read back all `4,096` pixels and verified exact quadrant colors inside every scissor rect (`inside=[576, 576, 576, 576]`) and untouched cleared background across every `4px` clipped border (`border=1792`, `max_diff=0`) on both adapters.
3. **3D Compute Dispatch (`Dispatch(4, 3, 2)`) -> `RWTexture3D<uint>` (`8x6x4` Volume UAV) Readback (`test_entry700_compute_dispatch_3d_uav_volume_readback`):** Dispatched `4 x 3 x 2` threadgroups of `[numthreads(2, 2, 2)]` threads covering all `192` voxels in an `8x6x4` `R32_UINT` `RWTexture3D<uint>`. Each invocation packed deterministic checksum bits combining `SV_GroupID`, `SV_GroupThreadID`, `SV_DispatchThreadID`, and `SV_GroupIndex` plus a hash and sentinel tag (`0xC`). Copied all 4 depth slices (`z = 0..4`) to a readback buffer via `CopyTextureToBuffer` (`src_array_slice = z`) and verified bit-exact equality across all `192/192` voxels against the CPU reference on both adapters.
4. **Zero-Leak Teardown:** Every test asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry700_bc1_bc4_bc5_multiviewport_and_3d_uav_dispatch.rs`
- `docs/devlog/entries/0700_m14_rhi_bc1_bc4_bc5_multiviewport_and_3d_uav_dispatch.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `test_entry700_bc1_bc4_bc5_upload_and_sampling` | PASS (`bc1_max_diff=0`, `bc4_max_diff=0`, `bc5_max_diff=0`, `gap_max_diff=0`, `regions=[224; 12]`) | PASS (`bc1_max_diff=0`, `bc4_max_diff=0`, `bc5_max_diff=0`, `gap_max_diff=0`, `regions=[224; 12]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `test_entry700_gs_multiviewport_and_inset_scissors` | PASS (`inside=[576, 576, 576, 576]`, `border=1792`, `max_diff=0`) | PASS (`inside=[576, 576, 576, 576]`, `border=1792`, `max_diff=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `test_entry700_compute_dispatch_3d_uav_volume_readback` | PASS (`matched=192/192` bit-exact voxels) | PASS (`matched=192/192` bit-exact voxels) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (17.84s; exFAT hard-link fallback notices only).
  - `cargo test -p al-rhi --test entry700_bc1_bc4_bc5_multiviewport_and_3d_uav_dispatch -- --nocapture`: 3 passed, 0 failed (1.50s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (3m 36s).
  - `cargo test -p al-rhi --test entry700_bc1_bc4_bc5_multiviewport_and_3d_uav_dispatch -- --nocapture`: 3 passed, 0 failed (0.38s).
  - `cargo run -p xtask -- policy`: `PASS (1323 files scanned under /mnt/d/AnotherLayer-wt-700)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-700)`.
