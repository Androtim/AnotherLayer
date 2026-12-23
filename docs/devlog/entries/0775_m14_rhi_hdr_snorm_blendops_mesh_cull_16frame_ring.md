# Entry #775: M14 `al-rhi` Dual-Adapter HDR/SNORM/Blend Ops, AS->MS Per-Primitive Culling, and 16-Frame Streaming Ring

**Date:** 2026-12-24
**Branch:** `entry775-m14-rhi-hdr-snorm-blendops-mesh-cull-16frame-ring`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry775_hdr_snorm_blendops_mesh_cull_and_16frame_ring.rs` to verify three major AAA D3D12-on-Vulkan rendering workloads end-to-end on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`):

1. **HDR & Packed/Signed Render Targets + All 5 Blend Ops:**
   - Renders 4-quadrant test patterns into `R11G11B10_FLOAT` (HDR values above `1.0`, up to `15.0`), `R10G10B10A2_UNORM` (10-bit RGB precision and all four 2-bit alpha steps `0/3..3/3`), `R16G16_SNORM`, and `R8G8_SNORM` (signed negative and positive values including `-0.75`, `+0.50`, `-1.0`, `+1.0`). Samples all four targets back into a `128x32` `R32G32B32A32_FLOAT` verification target and checks all `4096/4096` pixels.
   - Exercises all five D3D12 blend operations (`ADD`, `SUBTRACT`, `REV_SUBTRACT`, `MIN`, `MAX`) on both `R32G32B32A32_FLOAT` and `R16G16B16A16_FLOAT` with HDR and negative destination/source values, verifying all `1280/1280` pixels on `RGBA32F` and `1280/1280` pixels on `RGBA16F`.
2. **GPU-Driven `AS -> MS -> PS` Meshlet Pipeline with Per-Primitive `SV_CullPrimitive`, Per-Primitive Attributes, and Indirect Multi-Group Dispatch:**
   - Populates a device-local indirect mesh argument buffer `[4, 1, 1]` and executes `DispatchMeshIndirect`, spawning 4 Amplification Shader workgroups (one per row of a `4x4` tile grid). Each AS group packs its 4 tiles into `RowPayload` and calls `DispatchMesh(4, 1, 1, s_payload)` (16 meshlet workgroups total).
   - Each meshlet emits two `8x16` half-tiles (4 triangles, 8 vertices) with per-primitive `SV_CullPrimitive`, per-primitive `float4 color`, and per-primitive `uint prim_id`, covering all four cull patterns (`0b00`, `0b01`, `0b10`, `0b11`) with poison magenta on culled primitives.
   - Verifies all `4096/4096` pixels (`2048` surviving pixels matching exact per-primitive RGB and ID-encoded alpha, and `2048` culled pixels preserving the untouched clear color) on both adapters.
3. **16-Frame Streaming Upload Ring & Deferred Destruction Endurance Stress:**
   - Runs 16 consecutive frames in a triple-buffered (`RING_DEPTH = 3`) in-flight pipeline synchronized via a Vulkan timeline fence (`sync_wait = false`).
   - Each frame allocates 8 transient resources (upload buffer, structured SRV buffer, compute UAV texture, graphics RTV texture, auxiliary `RGBA16F` texture, 64 KiB upload and device-local churn buffers, and readback buffer; 128 transient resources total), runs compute + graphics passes, retires completed frames via `fence_wait_cpu`, verifies all `16_384/16_384` pixels bit-exact, destroys retired resources, and calls `retire_completed()`.
   - Confirms flat, bounded slab and memory usage across the first and second halves of the 16-frame run (`4` slabs / `16 MiB` on RTX 4060 Ti; `3` slabs / `12 MiB` on Lavapipe) and zero leaks on teardown.

No extra `al-rhi` source changes were needed: HDR/packed/signed render-target format translation, all five blend ops, `DispatchMeshIndirect` with `AS -> MS -> PS` per-primitive culling and attributes, and 16-frame timeline-fenced deferred resource retirement all worked cleanly out of the box on both adapters.

## Files Changed

- `crates/al-rhi/tests/entry775_hdr_snorm_blendops_mesh_cull_and_16frame_ring.rs`
- `docs/devlog/entries/0775_m14_rhi_hdr_snorm_blendops_mesh_cull_16frame_ring.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry775_hdr_packed_snorm_and_blend_ops_dual_adapter` | PASS (`formats=4096/4096 blend32=1280/1280 blend16=1280/1280`) | PASS (`formats=4096/4096 blend32=1280/1280 blend16=1280/1280`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry775_as_ms_ps_per_primitive_cull_and_indirect_dual_adapter` | PASS (`surviving_px=2048/2048 culled_px=2048/2048 total=4096/4096`) | PASS (`surviving_px=2048/2048 culled_px=2048/2048 total=4096/4096`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |
| `entry775_16frame_streaming_upload_ring_endurance_dual_adapter` | PASS (`frames=16/16 transients=128 slabs_h1=4 slabs_h2=4 res_h1=16777216B res_h2=16777216B`) | PASS (`frames=16/16 transients=128 slabs_h1=3 slabs_h2=3 res_h1=12582912B res_h2=12582912B`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-gpu-slot4`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --test entry775_hdr_snorm_blendops_mesh_cull_and_16frame_ring -j 2 -- -D warnings`: passed.
  - `cargo test -p al-rhi --test entry775_hdr_snorm_blendops_mesh_cull_and_16frame_ring -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`2.02s`).
  - `D:\AnotherLayer\target\debug\xtask.exe policy --root D:\AnotherLayer-wt-775`: passed.
  - `D:\AnotherLayer\target\debug\xtask.exe devlog-check --root D:\AnotherLayer-wt-775`: passed.
- **WSL Lavapipe (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot4`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo clippy -p al-rhi --test entry775_hdr_snorm_blendops_mesh_cull_and_16frame_ring -j 2 -- -D warnings`: passed.
  - `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p al-rhi --test entry775_hdr_snorm_blendops_mesh_cull_and_16frame_ring -j 2 -- --nocapture --test-threads=1`: 3 passed, 0 failed (`1.23s`).
