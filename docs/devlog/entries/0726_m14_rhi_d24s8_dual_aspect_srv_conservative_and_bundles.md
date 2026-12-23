# Entry #726: M14 `al-rhi` Dual-Adapter Verification for `R24G8_TYPELESS` Dual-Aspect Depth+Stencil SRVs, Compute-VB Depth Clamping, and Secondary Bundle Replay

**Date:** 2026-12-23
**Branch:** `entry726-m14-rhi-d24s8-dual-aspect-srv-conservative-and-bundles`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry726_d24s8_dual_aspect_srv_conservative_and_bundles.rs` verifying three D3D12-to-Vulkan execution paths directly on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`). All three tests passed with exact pixel readbacks, zero teardown leaks, and zero defects surfaced in `crates/al-rhi/`.

### Tests Passed on Both Adapters

1. **`entry726_d24s8_dual_aspect_depth_and_stencil_srv_readback`:** Created a `32x32` `R24G8_TYPELESS` depth-stencil texture, cleared it to `depth=1.0, stencil=0`, rendered the left half at `z=0.25` with stencil `REPLACE=0x05` and the right half at `z=0.75` with stencil `REPLACE=0x0A`, transitioned `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE`, and simultaneously bound both a depth SRV (`R24_UNORM_X8_TYPELESS`) and a stencil SRV (`X24_TYPELESS_G8_UINT`) in one pixel shader. Verified `1024/1024` pixels on both adapters with exact stencil values (`0x05` left, `0x0A` right), matching depth (`0.25` left, `0.75` right), and zero mismatch between `SampleLevel` and `Load`.
2. **`entry726_compute_vb_feedback_and_depth_clamp`:** Ran a compute shader writing 4 quads (24 vertices, 32-byte stride) into a device-local `RWByteAddressBuffer`: two at out-of-range depths (`z=-0.5` red, `z=1.5` green) and two at normal depths (`z=0.3` blue, `z=0.7` yellow). Transitioned `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER` and drew with `depth_clamp_enable = true` (`DepthClipEnable = false`), encoding post-clamp `SV_Position.z` into alpha. Verified all `4096/4096` pixels on both adapters (`z=-0.5` clamped to `0.0`, `z=1.5` clamped to `1.0`), then contrasted against a `depth_clamp_enable = false` (`DepthClipEnable = true`) pass where both out-of-range quads were clipped to clear color while the normal-depth quads rendered intact (`4096/4096`).
3. **`entry726_execute_bundle_secondary_quadrant_replay`:** Recorded a single reusable 2-draw command bundle (background quad with `InlineConstants` + `D3D12_BLEND_BLEND_FACTOR`, followed by an inset quad reading slot-0 vertex data + `InlineConstants` bias) and replayed the exact same bundle 4 times via `D3d12ExecCommand::ExecuteBundle` (real `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffers) across 4 distinct `32x32` viewport, scissor, blend-factor, and vertex-buffer-offset quadrants in a `64x64` render target in one submission. Verified all `4096/4096` pixels bit-exact on both adapters.
4. **Zero-Leak Teardown:** Every test destroyed all resources and asserted `active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry726_d24s8_dual_aspect_srv_conservative_and_bundles.rs`
- `docs/devlog/entries/0726_m14_rhi_d24s8_dual_aspect_srv_conservative_and_bundles.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry726_d24s8_dual_aspect_depth_and_stencil_srv_readback` | PASS (`1024/1024`, depth `0.25/0.75`, stencil `0x05/0x0A`) | PASS (`1024/1024`, depth `0.25/0.75`, stencil `0x05/0x0A`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry726_compute_vb_feedback_and_depth_clamp` | PASS (`depth_clamp=true`, `clamp=4096/4096`, `clip=4096/4096`) | PASS (`depth_clamp=true`, `clamp=4096/4096`, `clip=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry726_execute_bundle_secondary_quadrant_replay` | PASS (`4096/4096` across 4 secondary bundle replays) | PASS (`4096/4096` across 4 secondary bundle replays) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry726_d24s8_dual_aspect_srv_conservative_and_bundles -- --nocapture --test-threads=1`: 3 passed, 0 failed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (1m 10s).
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry726_d24s8_dual_aspect_srv_conservative_and_bundles -- --nocapture --test-threads=1`: 3 passed, 0 failed (0.26s).
  - `cargo run -p xtask -- policy`: passed.
  - `cargo run -p xtask -- devlog-check`: passed.
