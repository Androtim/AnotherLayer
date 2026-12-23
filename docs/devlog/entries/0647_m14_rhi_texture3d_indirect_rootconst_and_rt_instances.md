# Entry #647: M14 `al-rhi` Dual-Adapter Verification for `Texture3D` Trilinear Sampling, Multi-Argument `ExecuteIndirect`, and Multi-Instance DXR TLAS

## Summary

Extended `crates/al-rhi` with multi-argument `ExecuteIndirect` support (`D3d12ExecIndirectArg` and `D3d12ExecCommand::ExecuteIndirect`) and added `crates/al-rhi/tests/entry647_texture3d_indirect_and_rt_instances.rs` to verify three graphics and ray-tracing paths on both physical hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **`Texture3D` Volumetric UAV Write, Enhanced Barriers, and Trilinear `SampleLevel`:** Writes a non-monotonic per-slice RGB pattern into a `16x16x8` `R8G8B8A8_UNORM` 3D volume via compute (`RWTexture3D`), transitions it with `EnhancedBarriers` from `UNDEFINED` to `UNORDERED_ACCESS` and then `SHADER_RESOURCE`, and samples both exact-slice centers and mid-slice / asymmetric Z-interpolated coordinates in a pixel shader. All 8 probes matched the analytic trilinear reference within tolerance on both adapters with zero teardown leaks.
2. **Multi-Argument `ExecuteIndirect` (`SetRootConstants` + `DrawIndexedInstanced`):** Added `D3d12ExecIndirectArg::{SetRootConstants, DrawIndexedInstanced}`, `D3d12ExecCommand::ExecuteIndirect`, descriptor budget accounting in `mod.rs`, and `record_execute_indirect_multi_arg` in `indirect.rs` (wired across both primary and secondary bundle recording in `submit.rs`). A single `ExecuteIndirect` call with padded `64`-byte records (including trailing `0xDEAD_BEEF` sentinels) updates inline root constants for quadrant offset, scale, and RGBA color across 4 indexed quads (`draw_calls = 4`). A second pass clamps execution via a GPU count buffer set to `2` (`draw_calls = 2`), verifying TL and TR match while BL and BR remain clear.
3. **Multi-Instance DXR TLAS (`RayQuery` with `InstanceID`, `InstanceMask`, and Transforms):** Builds a 2-BLAS, 4-instance TLAS combining scale, translation, overlap occlusion, and a 90-degree CCW rotation plus a 24-bit `InstanceID` (`0x0045_6789`) across masks `0x01` and `0x02`. Traces `16x16` grids for ray masks `0x01`, `0x02`, and `0xFF` (`768` rays total), checking bit-for-bit `CommittedInstanceID()`, `CommittedPrimitiveIndex()`, ray distance `t`, occlusion, and mask-out misses. Both adapters verified `768/768` rays (`hits=[26, 22, 32]`) with zero leaks.

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed (before final `rustfmt` wrap-only tweak in `submit.rs`).
  - `cargo test -p al-rhi --test entry647_texture3d_indirect_and_rt_instances -- --nocapture`: 3 passed, 0 failed (1.35s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0` on all 3 tests.
  - `cargo test -p al-rhi --lib -q`: 304 passed, 0 failed (60.47s).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry647_texture3d_indirect_and_rt_instances -- --nocapture`: 3 passed, 0 failed (1.05s); `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0` on all 3 tests.
  - `cargo test -p al-rhi --lib -q`: 358 passed, 0 failed, 1 ignored (8.79s).
