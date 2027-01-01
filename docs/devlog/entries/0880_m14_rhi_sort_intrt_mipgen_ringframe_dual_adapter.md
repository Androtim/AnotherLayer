# Entry #880: M14 `al-rhi` Dual-Adapter Compute Groupshared Bitonic Sort + `RWByteAddressBuffer` Atomic Histogram, Integer RTV Picking + Edge Highlight, 7-Level Compute Mip-Chain Generation, and 8-Frame Pipelined Ring-Buffer CBV Stress E2E

**Date:** 2027-01-01
**Branch:** `entry880-m14-rhi-sort-intrt-mipgen-ringframe-dual-adapter`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry880_sort_intrt_mipgen_ringframe_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Groupshared Bitonic Sort (256 Keys) + `RWByteAddressBuffer` Atomic 16-Bin Histogram (`entry880_bitonic_sort_groupshared_atomic_histogram_dual_adapter`):**
   - Uploads 256 deterministic pseudo-random `u32` keys and a zero-initialized 16-bucket `RWByteAddressBuffer` histogram.
   - Dispatches a single `[numthreads(256, 1, 1)]` `cs_5_0` compute shader that loads keys into `groupshared uint s_keys[256]`, atomically increments the 16 top-nibble buckets via `Histogram.InterlockedAdd`, runs a full 8-stage bitonic sort synchronized with `GroupMemoryBarrierWithGroupSync()`, and writes the sorted keys to `RWStructuredBuffer<uint>`.
   - Confirms exact `256/256` sorted key parity (`min=0x0135a3f1`, `max=0xfe1d23e4`), monotonic non-decreasing order, exact `16/16` histogram bin counts (`sum == 256`), and zero-leak teardown.

2. **Integer Render Target (`R32_UINT` and `R32G32B32A32_UINT` Object-ID Picking Buffer) + `Texture2D<uint>::Load` / `Texture2D<uint4>::Load` Edge-Highlight Pass (`entry880_integer_rtv_object_id_picking_edge_highlight_dual_adapter`):**
   - Renders four distinct integer object IDs (`0x1111_0001..0x4444_0004`, with Object 4 overlapping inner corners of Objects 1-3 so both object-to-background and object-to-object borders exist) into a `64x64` unblended integer RTV using a `DXGI_FORMAT_R32_UINT` vertex attribute and `nointerpolation`.
   - Transitions `RENDER_TARGET -> PIXEL_SHADER_RESOURCE`, reads exact integer IDs via `Texture2D<uint>::Load` (`R32_UINT`) and `Texture2D<uint4>::Load` (`R32G32B32A32_UINT`, validating all four lanes including XOR/mask/magic tags), colorizes each ID, and highlights 4-neighbor ID boundaries (`341` edge pixels).
   - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) for both integer RTV formats plus zero-leak teardown.

3. **Full 7-Level Compute Mip-Chain Generation (`64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1`) (`entry880_compute_mip_chain_7level_64_to_1_dual_adapter`):**
   - Uploads a 4-quadrant color pattern with zero-mean `+/-16` checkerboard modulation to mip 0 of a 7-mip `R8G8B8A8_UNORM` texture.
   - Iteratively dispatches a `2x2` box-filter `cs_5_0` compute shader from mip `N` (single-mip SRV) into mip `N+1` (single-mip `RWTexture2D` UAV) with per-subresource `EnhancedBarriers` transitions across all six downsample steps.
   - Reads back all 7 mip levels (`5461/5461` total texels) and confirms `0 LSB` exact parity down to mip 6 (`1x1` = `[128, 128, 88, 255]`) plus zero-leak teardown.

4. **8-Frame Pipelined Ring-Buffer CBV Stress (`256`-byte Aligned Dynamic CBV Offsets + Timeline Fences) (`entry880_ring_buffer_cbv_8frame_pipeline_stress_dual_adapter`):**
   - Runs 8 consecutive asynchronous (`sync_wait: false`) frames sharing a single 4-slot (`1024`-byte) upload ring-buffer with `256`-byte aligned CBV views (`D3d12ExecUploadSlice::new` + `UniformBuffer { offset, size: 256 }`) and a single 4-slot readback ring-buffer, synchronized via a monotonic `VK_KHR_timeline_semaphore` fence.
   - Waits on timeline value `frame - 3` before reusing each ring slot, reads back via `readback_buffer_slice_nowait`, and confirms `8/8` unique animated frames (`32768/32768` total pixels, `<= 1 LSB`), final timeline value `8`, and zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry880_sort_intrt_mipgen_ringframe_dual_adapter.rs`
- `docs/devlog/entries/0880_m14_rhi_sort_intrt_mipgen_ringframe_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry880_bitonic_sort_groupshared_atomic_histogram_dual_adapter` | PASS (`sorted=256/256, hist_sum=256, bins=16/16 exact`) | PASS (`sorted=256/256, hist_sum=256, bins=16/16 exact`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry880_integer_rtv_object_id_picking_edge_highlight_dual_adapter` | PASS (`R32_UINT` + `R32G32B32A32_UINT`, `4096/4096`, `edges=341`, `max_diff=1 LSB`) | PASS (`R32_UINT` + `R32G32B32A32_UINT`, `4096/4096`, `edges=341`, `max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry880_compute_mip_chain_7level_64_to_1_dual_adapter` | PASS (`mips=7/7, texels=5461/5461, mip6=[128,128,88,255], max_diff=0 LSB`) | PASS (`mips=7/7, texels=5461/5461, mip6=[128,128,88,255], max_diff=0 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry880_ring_buffer_cbv_8frame_pipeline_stress_dual_adapter` | PASS (`frames=8/8, ring_slots=4, fence=8, pixels=32768/32768, max_diff=1 LSB`) | PASS (`frames=8/8, ring_slots=4, fence=8, pixels=32768/32768, max_diff=1 LSB`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry880_sort_intrt_mipgen_ringframe_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`1.06s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry880_sort_intrt_mipgen_ringframe_dual_adapter -j 3 -- --test-threads=1 --nocapture`: 4 passed, 0 failed (`1.31s`).
- **Policy & Devlog Checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy --root C:\AnotherLayer-wt-880`: passed.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check --root C:\AnotherLayer-wt-880`: passed.
