# Entry #643: M14/M15 `al-rhi` Live Dual-Adapter Mesh Shaders, Two-Sided Stencil Ops, and 16-Wave Async Stress

## Summary

Added `crates/al-rhi/tests/entry643_mesh_shader_stencil_and_copy_stress.rs` to verify three graphics and queue-synchronization paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **Hardware Mesh Shader (`DispatchMesh` / `VK_EXT_mesh_shader`):** Dynamically checks `supports_mesh_shader()`. On capable adapters it compiles an HLSL `ms_6_5` mesh shader plus `ps_6_6` pixel shader, emits two colored triangles across two workgroups (`DispatchMesh(2, 1, 1)`), and confirms exact RGBA readback for left (`[255, 0, 0, 255]`), right (`[0, 255, 0, 255]`), background (`[0, 0, 255, 255]`), and center gap (`[0, 0, 255, 255]`). On adapters without mesh-shader support it verifies the executor returns a clean unsupported error without leaking resources.
2. **Two-Sided Stencil Operations (`D24_UNORM_S8_UINT`):** Draws overlapping front-facing (`INCR_SAT`: `0 -> 1`) and back-facing (`INVERT`: `0 -> 255`, `1 -> 254`) triangles with `CULL_NONE` and distinct `FrontFace` and `BackFace` stencil state, probes each stencil value into color, then applies `DECR_SAT` (`1 -> 0`) on a sub-region. All five regions match exact RGBA values on both adapters: front-only (`[255, 0, 0, 255]`), back-only (`[0, 255, 0, 255]`), overlap (`[255, 255, 0, 255]`), background (`[0, 0, 255, 255]`), and decremented sub-region (`[0, 255, 255, 255]`).
3. **Cross-Queue `CopyBufferRegion` Gather/Scatter and 16-Wave Stress:** Uploads 16 slices in scrambled order and chains 16 waves across `Copy` -> `Compute` -> `Direct` graphics queues strictly through monotonic timeline semaphores. Reads back all 16 transformed compute buffer slices and all 16 rendered `4x4` tiles in a `16x16` RGBA8 target, confirming exact results and zero teardown leaks.

No production bugs were surfaced in `crates/al-rhi/`; all three workloads executed cleanly with zero leaked slabs, bytes, or pending destroys (`active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`).

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo test -p al-rhi --test entry643_mesh_shader_stencil_and_copy_stress -- --nocapture`: 3 passed, 0 failed (1.37s).
  - `cargo test -p al-rhi --lib -q`: 303 passed, 0 failed (54.42s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry643_mesh_shader_stencil_and_copy_stress -- --nocapture`: 3 passed, 0 failed (0.93s).
  - `cargo test -p al-rhi --lib -q`: 357 passed, 0 failed, 1 ignored (6.79s).
