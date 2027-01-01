# Entry #908: M14 `al-rhi` Dual-Adapter Compute Atomic Histogram Indirect Draw, 4-Mip Sampler Address-Mode Matrix, AAA Z-Prepass Equal-Depth Shading, and 3-Queue 6-Frame Ring-Buffer Stress Soak E2E

**Date:** 2027-01-01
**Branch:** `feat/entry908-m14-gpu-hist-sampler-zprepass-6frame`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry908_hist_sampler_zprepass_6frame_dual_adapter.rs` verifying four end-to-end D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Compute Atomic Histogram -> Indirect `DrawInstanced` Visualization (`entry908_compute_atomic_hist_indirect_draw_dual_adapter`):**
   - Compute Pass 1 (`[numthreads(64, 1, 1)]`, 64 groups) builds a 16-bin atomic histogram (`InterlockedAdd`) over 4096 deterministically scattered values (12 active bins with distinct counts summing to 4096, plus 4 empty bins at indices `0, 5, 10, 15`).
   - Compute Pass 2 (`[numthreads(16, 1, 1)]`) compacts active bins into a 16-byte-stride `D3D12_DRAW_ARGUMENTS` indirect buffer (`vertexCount=6, instanceCount=1, startVertex=0, startInstance=bin`) and atomically increments a GPU draw-count buffer.
   - Graphics Pass 3 renders proportional colored bars into a `128x64` `R8G8B8A8_UNORM` RTV via counted `DrawIndirect` (`vkCmdDrawIndirectCount`) using a per-instance bin-ID vertex buffer (`firstInstance = bin`) with 1px dark separators between columns.
   - Readback verifies exact 16-bin counts, exact GPU active draw count (`12`), exact bar heights (`3072` bar pixels, `5120` background pixels), zero bin bleed (`mismatches=0` across all 8192 pixels), and zero-leak teardown.

2. **4-Mip Address-Mode Sampler Matrix (`WRAP` / `MIRROR` / `CLAMP` / `BORDER`) (`entry908_mip4_sampler_address_modes_dual_adapter`):**
   - Uploads a 4-mip color-coded `Texture2D` (`32x32` mip 0, `16x16` mip 1, `8x8` mip 2, `4x4` mip 3) where each `(mip, horizontal_band)` carries a distinct solid RGBA signature.
   - Binds four point samplers (`WRAP`, `MIRROR`, `CLAMP`, and `BORDER` with explicit custom border RGBA `[0.50, 0.10, 0.75, 1.0]`) and renders a `64x64` 4x4 cell matrix sampling across out-of-range UVs (`-0.5..1.5`) with explicit `SampleLevel` mips `0..3`.
   - Readback verifies all four address modes produce four mutually distinct colors at out-of-range coordinates (`u = -0.3125`), exact border hits (`512`), full 4096-pixel parity (`mismatches=0`), and zero-leak teardown.

3. **AAA Depth-Prepass -> `COMPARISON_FUNC_EQUAL` Zero-Overdraw Shading (`entry908_zprepass_equal_zero_overdraw_dual_adapter`):**
   - Pass 1 writes three overlapping quads at distinct depths (`z = 0.80, 0.50, 0.20`) in mixed order into a `64x64` `D32_FLOAT` DSV with `RenderTargetWriteMask = 0` and a poison-magenta pixel shader.
   - Transitions the DSV from `DEPTH_WRITE` to `DEPTH_READ`, then executes Pass 2 in worst-case reverse painter's order (Front, Middle, Back) with `depth_write = false` (`DEPTH_WRITE_MASK_ZERO`) and `D3D12_COMPARISON_FUNC_EQUAL`.
   - Readback verifies zero poison-magenta leaks (`poison_hits=0`), exact frontmost layer colors across all 4096 pixels (`bg=1792, back=1280, mid=768, front=256`, `mismatches=0`), zero Z-fighting or overdraw bleed, and zero-leak teardown.

4. **3-Queue (`COPY` -> `COMPUTE` -> `DIRECT`) 6-Frame Ring-Buffer Stress Soak (`entry908_3queue_6frame_ring_soak_dual_adapter`):**
   - Executes 6 frames (`frame 0..5`) cycling across 2 ring-buffer slots (`slot = frame % 2`) with explicit `fence_wait_cpu` synchronization before reusing each slot's upload, compute, RTV, and readback resources.
   - Every frame chains `D3d12ExecQueueKind::Copy` upload (queue slot `2`) -> timeline fence -> `D3d12ExecQueueKind::Compute` vertex/color transform (queue slot `1`) -> timeline fence -> `D3d12ExecQueueKind::Direct` draw and readback (queue slot `0`) -> timeline fence (`fence = 3, 6, 9, 12, 15, 18`).
   - Readback verifies every frame `0..5` matches its unique per-frame RGB signature and transformed quad location (`256` foreground pixels, `mismatches=0`) with zero stale slot bleed, plus zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry908_hist_sampler_zprepass_6frame_dual_adapter.rs`
- `docs/devlog/entries/0908_m14_rhi_hist_sampler_zprepass_6frame_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry908_compute_atomic_hist_indirect_draw_dual_adapter` | PASS (`draw_count=12, bar_px=3072, bg_px=5120, mismatches=0`) | PASS (`draw_count=12, bar_px=3072, bg_px=5120, mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry908_mip4_sampler_address_modes_dual_adapter` | PASS (`custom_border=true, border_hits=512, mismatches=0, wrap=[240,128,24,255], mirror=[240,80,24,255], clamp=[240,32,24,255], border=[127,25,191,255]`) | PASS (`custom_border=true, border_hits=512, mismatches=0, wrap=[240,128,24,255], mirror=[240,80,24,255], clamp=[240,32,24,255], border=[128,26,191,255]`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry908_zprepass_equal_zero_overdraw_dual_adapter` | PASS (`counts=[1792,1280,768,256], poison_hits=0, mismatches=0`) | PASS (`counts=[1792,1280,768,256], poison_hits=0, mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry908_3queue_6frame_ring_soak_dual_adapter` | PASS (`frames 0..5, queues=(2,1,0), fence=3..18, fg_px=256, mismatches=0`) | PASS (`frames 0..5, queues=(2,1,0), fence=3..18, fg_px=256, mismatches=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry908_hist_sampler_zprepass_6frame_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.73s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry908_hist_sampler_zprepass_6frame_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`2.41s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
