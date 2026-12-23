# Entry #747: M14 `al-rhi` Dual-Adapter Simultaneous Read-Only DSV + Depth SRV, Multi-Stream Instancing with Step Rate > 1, and Live GPU Wave/Subgroup + 2x2 Quad Intrinsics

**Date:** 2026-12-23
**Branch:** `entry747-m14-rhi-readonly-dsv-srv-wave-instancing`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry747_readonly_dsv_srv_wave_instancing.rs` verifying three D3D12-to-Vulkan execution paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests executed with zero skips (`vertex_divisor=true`, `subgroup_arith=true`, `subgroup_quad=true` on both adapters), passed all pixel and thread assertions, and tore down with zero memory leaks. No defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry747_readonly_dsv_depth_srv_soft_particle_pass`:**
   - Rendered 4 opaque vertical bands at depths `0.20`, `0.50`, `0.65`, and `0.90` into an `R32_TYPELESS` (`D32_FLOAT` DSV) depth texture and `R8G8B8A8_UNORM` color target (`64x64`), leaving untouched top and bottom background margins.
   - Transitioned the depth buffer from `DEPTH_WRITE` to `DEPTH_READ | PIXEL_SHADER_RESOURCE`, then bound the exact same depth texture in a second render pass as both a read-only DSV (`depth_enable = true`, `depth_write = false`, `LESS_EQUAL`) and an `R32_FLOAT` depth SRV sampled by the pixel shader (`SampleLevel` with point clamp).
   - Drew a soft-particle quad at `fragDepth = 0.40` computing `fade = saturate((sceneDepth - fragDepth) * 2.5)`, followed by a second probe quad in band 1 at `fragDepth = 0.45` proving `depth_write = false` left the underlying `0.50` scene depth intact.
   - Verified all `4096/4096` pixels (`1024` background margin, `768` hardware-occluded band 0, `2048` depth-faded bands 1-3, and `256` depth-write-off probe pixels) on both RTX 4060 Ti and Lavapipe.
2. **`entry747_multistream_instancing_step_rate_and_offsets`:**
   - Bound three vertex streams simultaneously: Per-Vertex Slot 0 (`step_rate = 0`), Per-Instance Slot 1 (`step_rate = 1`, per-instance NDC transform + `R, G`), and Per-Instance Slot 2 (`step_rate = 2`, pair-shared `B, A`), with poisoned sentinel entries in all skipped leading vertex and instance slots.
   - Executed both non-indexed `DrawInstanced` (`StartVertexLocation = 6`, `StartInstanceLocation = 2`) and indexed `DrawIndexedInstanced` (`BaseVertexLocation = 4`, `StartInstanceLocation = 2`) for 8 instances in a 4x2 grid, folding `SV_InstanceID` into the red channel.
   - Verified all `4096/4096` pixels exact (`max_diff = 0`) on both passes across both adapters.
3. **`entry747_gpu_wave_subgroup_and_ps_quad_intrinsics`:**
   - **Compute Wave Intrinsics (`cs_6_0`, `[numthreads(64, 1, 1)]`):** Executed `WaveGetLaneCount`, `WaveGetLaneIndex`, `WaveActiveSum`, `WavePrefixSum`, `WaveActiveBallot`, and `WaveReadLaneFirst` in a single live dispatch and verified adapter-independent per-wave invariants across all `64/64` threads (`2x32` waves on RTX 4060 Ti, `8x8` waves on Lavapipe).
   - **Pixel Shader 2x2 Quad Derivatives & Exchange (`ps_6_0`, `32x32` `R32G32B32A32_FLOAT`):** Verified exact `ddx`/`ddy` screen-space derivatives (`1024/1024` pixels) and `QuadReadAcrossX`, `QuadReadAcrossY`, and `QuadReadAcrossDiagonal` 2x2 quad exchanges (`1024/1024` pixels) on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs = 0`, `resident_bytes = 0`, `pending_res = 0`, `pending_slabs = 0`, `tracked = 0`, and `recycled = (0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry747_readonly_dsv_srv_wave_instancing.rs`
- `docs/devlog/entries/0747_m14_rhi_readonly_dsv_srv_wave_instancing.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry747_readonly_dsv_depth_srv_soft_particle_pass` | PASS (`bg=1024`, `occluded=768`, `faded=2048`, `probe=256`) | PASS (`bg=1024`, `occluded=768`, `faded=2048`, `probe=256`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry747_multistream_instancing_step_rate_and_offsets` | PASS (`DrawInstanced=4096/4096`, `DrawIndexedInstanced=4096/4096`) | PASS (`DrawInstanced=4096/4096`, `DrawIndexedInstanced=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry747_gpu_wave_subgroup_and_ps_quad_intrinsics` | PASS (`cs_waves=2x32`, `ddx/ddy=1024/1024`, `quad=1024/1024`) | PASS (`cs_waves=8x8`, `ddx/ddy=1024/1024`, `quad=1024/1024`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry747_readonly_dsv_srv_wave_instancing -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry747_readonly_dsv_srv_wave_instancing -- --nocapture --test-threads=1`: 3 passed, 0 failed.
  - `cargo run -p xtask -- policy --root D:\AnotherLayer-wt-747`: passed.
  - `cargo run -p xtask -- devlog-check --root D:\AnotherLayer-wt-747`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry747_readonly_dsv_srv_wave_instancing -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry747_readonly_dsv_srv_wave_instancing -- --nocapture --test-threads=1`: 3 passed, 0 failed.
